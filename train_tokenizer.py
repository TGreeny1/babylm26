# train_tokenizer.py
import argparse
import os
import re
import shutil

import numpy as np
from datasets import load_from_disk
from sentencepiece import SentencePieceTrainer

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, nargs='+', default=['data/baseline_dataset'],
                    help='One or more datasets saved by data.py; their train splits are combined')
parser.add_argument('--model_prefix', type=str, default='tokenizer')
parser.add_argument('--vocab_size', type=int, default=40000,
                    help='0 = the minimum size sentencepiece accepts (the original Qwenfant recipe)')
parser.add_argument('--max_texts', type=int, default=None,
                    help='Sample at most this many texts in total, split evenly across the datasets')
parser.add_argument('--hf_dir', type=str, default=None,
                    help='Also save a Hugging Face tokenizer folder here, usable as --tokenizer in train.py')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()


def iter_texts(paths, max_texts, seed):
    rng = np.random.default_rng(seed)
    for path in paths:
        train = load_from_disk(path)['train']
        if max_texts is not None:
            n = min(len(train), max_texts // len(paths))
            train = train.select(np.sort(rng.choice(len(train), n, replace=False)))
        print(f"{path}: {len(train):,} texts")
        for batch in train.iter(batch_size=1000):
            yield from batch['text']


prefix_dir = os.path.dirname(args.model_prefix)
if prefix_dir:
    os.makedirs(prefix_dir, exist_ok=True)


def train_spm(vocab_size):
    SentencePieceTrainer.train(
        sentence_iterator=iter_texts(args.dataset, args.max_texts, args.seed),
        model_prefix=args.model_prefix,
        vocab_size=vocab_size,
        character_coverage=0.9995,
        # character_coverage=1.0,
        max_sentencepiece_length=9,
        # Packed chunks (512 words) are longer than the 4,192-byte default and would be skipped.
        max_sentence_length=1 << 16,
        byte_fallback=True,
        model_type='bpe',
        pad_piece='<pad>',
        bos_piece='<s>',
        eos_piece='</s>',
        unk_piece='<unk>',
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
    )


if args.vocab_size > 0:
    train_spm(args.vocab_size)
else:
    # --vocab_size 0: the smallest vocabulary sentencepiece accepts (characters + bytes +
    # special pieces), as in the original recipe. sentencepiece reports it when too small.
    try:
        train_spm(16)  # room for the 4 special pieces, far below any real minimum
    except RuntimeError as e:
        match = re.search(r"Vocabulary size is smaller than required_chars\. \d+ vs (\d+)", str(e))
        if match is None:
            raise
        min_size = int(match.group(1))
        print(f"Minimum vocabulary size: {min_size}")
        train_spm(min_size)


def save_hf_tokenizer(spm_path, out_dir):
    """Save a Hugging Face tokenizer that reproduces the sentencepiece BPE model exactly.

    Don't load the .model through DebertaV2Tokenizer: in transformers 5 it always
    rebuilds a Unigram model with byte fallback off, which on German gives ~50% more
    tokens than the trained BPE and <unk> for unseen characters. train.py loads this
    folder with AutoTokenizer (its tokenizer_class isn't DebertaV2Tokenizer).
    """
    import types
    from tokenizers import decoders
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import SentencePieceExtractor, SpmConverter

    class BPEExtractor(SentencePieceExtractor):
        # transformers 5.5's SpmConverter passes vocab scores where extract() expects a model class.
        def extract(self, _vocab_scores=None):
            out = super().extract(BPE)
            return out["vocab"], out["merges"]

    class BPESpmConverter(SpmConverter):
        SpmExtractor = BPEExtractor
        handle_byte_fallback = True

    backend = BPESpmConverter(types.SimpleNamespace(vocab_file=spm_path)).converted()
    # Turn <0xNN> byte tokens back into characters when decoding.
    backend.decoder = decoders.Sequence([
        decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0),
    ])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        cls_token="<s>",
        sep_token="</s>",
        mask_token="<unk>",
    )
    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save_pretrained(out_dir)
    shutil.copy(spm_path, os.path.join(out_dir, 'spm.model'))  # kept for reference only

    # Check the conversion on a few training texts.
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    samples = list(iter_texts(args.dataset, 50 * len(args.dataset), args.seed + 1))
    same = sum(tokenizer(t, add_special_tokens=False)['input_ids'] == sp.encode(t) for t in samples)
    print(f"Saved Hugging Face tokenizer to {out_dir}: matches sentencepiece on {same}/{len(samples)} sample texts")
    if same != len(samples):
        print("WARNING: the Hugging Face tokenizer differs from the sentencepiece model")


if args.hf_dir:
    save_hf_tokenizer(f"{args.model_prefix}.model", args.hf_dir)
