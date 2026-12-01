import math

DEFAULT_CHUNK_TOKENS = 240
DEFAULT_OVERLAP_TOKENS = 48


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def chunk_transcription(
    text,
    tokenizer,
    chunk_tokens=DEFAULT_CHUNK_TOKENS,
    overlap_tokens=DEFAULT_OVERLAP_TOKENS,
):
    if not text or not text.strip():
        return []

    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")

    encoded = tokenizer(
        text,
        max_length=chunk_tokens,
        stride=overlap_tokens,
        truncation=True,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )

    chunks = []
    for input_ids, offsets in zip(encoded["input_ids"], encoded["offset_mapping"]):
        content_offsets = [(start, end) for start, end in offsets if start != end]
        chunk_text = tokenizer.decode(input_ids, skip_special_tokens=True).strip()

        if not chunk_text or not content_offsets:
            continue

        chunks.append(
            {
                "text": chunk_text,
                "start_char": int(content_offsets[0][0]),
                "end_char": int(content_offsets[-1][1]),
                "n_tokens": len(input_ids),
            }
        )

    return chunks


def build_chunks(
    df,
    tokenizer,
    chunk_tokens=DEFAULT_CHUNK_TOKENS,
    overlap_tokens=DEFAULT_OVERLAP_TOKENS,
):
    chunks = []

    for doc_id, row in enumerate(df.itertuples(index=False)):
        specialty = _text(row.medical_specialty)
        sample_name = _text(row.sample_name)
        transcription = _text(row.transcription)

        doc_chunks = chunk_transcription(
            transcription,
            tokenizer,
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )

        for chunk_index, chunk in enumerate(doc_chunks):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}:{chunk_index}",
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "n_tokens": chunk["n_tokens"],
                    "specialty": specialty,
                    "sample_name": sample_name,
                }
            )

    return chunks


def build_documents(df):
    documents = []

    for doc_id, row in enumerate(df.itertuples(index=False)):
        documents.append(
            {
                "id": str(doc_id),
                "description": _text(row.description),
                "specialty": _text(row.medical_specialty),
                "sample_name": _text(row.sample_name),
            }
        )

    return documents
