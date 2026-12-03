byte_premiums = {
    'eng': 1,
    'nld': 1.051606,
    'zho': 0.935966,
    'deu': 1.188730,  # FLORES+ dev, computed by data.compute_byte_premium
}

eng_100M_bytes = 539181484
eng_33M_bytes = eng_100M_bytes // 3
nld_33M_bytes = eng_33M_bytes * byte_premiums['nld']
zho_33M_bytes = eng_33M_bytes * byte_premiums['zho']

def count_bytes(batch):
    return {'bytes': [len(text.encode('utf-8')) for text in batch['text']]}

def filter_to_byte_budget(dataset, max_bytes):
    total = 0
    end = 0
    for nbytes in dataset['bytes']:
        if total + nbytes > max_bytes:
            break
        total += nbytes
        end += 1
    return dataset.select(range(end))


def _split_text_by_bytes(text, chunk_size):
    encoded = text.encode("utf-8")
    if len(encoded) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(encoded):
        end = min(start + chunk_size, len(encoded))
        if end < len(encoded):
            while end > start and (encoded[end] & 0xC0) == 0x80:
                end -= 1
            if end == start:
                end = start + 1
                while end < len(encoded) and (encoded[end] & 0xC0) == 0x80:
                    end += 1
        chunks.append(encoded[start:end].decode("utf-8"))
        start = end
    return chunks

def iter_pack_texts_by_words(texts, chunk_size):
    """Yield the chunks of _pack_texts_by_words one at a time (texts can be any iterable)."""
    current = []
    current_len = 0

    for text in texts:
        words = text.split()
        n_words = len(words)

        if n_words > chunk_size:
            if current:
                yield " ".join(current)
                current = []
                current_len = 0
            for start in range(0, n_words, chunk_size):
                yield " ".join(words[start : start + chunk_size])
            continue

        if current_len > 0 and current_len + n_words > chunk_size:
            yield " ".join(current)
            current = words
            current_len = n_words
        else:
            current.extend(words)
            current_len += n_words

    if current:
        yield " ".join(current)

def _pack_texts_by_words(texts, chunk_size):
    return list(iter_pack_texts_by_words(texts, chunk_size))

def _pack_texts_by_bytes(texts, chunk_size):
    chunks = []
    current_parts = []
    current_len = 0

    def flush():
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append(" ".join(current_parts))
            current_parts = []
            current_len = 0

    for text in texts:
        text_bytes = _text_byte_len(text)

        if text_bytes > chunk_size:
            flush()
            chunks.extend(_split_text_by_bytes(text, chunk_size))
            continue

        sep_bytes = 1 if current_parts else 0
        if current_len > 0 and current_len + sep_bytes + text_bytes > chunk_size:
            flush()
            current_parts = [text]
            current_len = text_bytes
        else:
            current_parts.append(text)
            current_len += sep_bytes + text_bytes

    flush()
    return chunks

def pack_texts(texts, chunk_size, mode="words"):
    if mode == "bytes":
        return _pack_texts_by_bytes(texts, chunk_size)
    return _pack_texts_by_words(texts, chunk_size)

def _text_byte_len(text):
    return len(text.encode("utf-8"))