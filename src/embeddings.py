import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import (
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    _text,
    build_chunks,
    build_documents,
)

DATA_PATH = Path(__file__).parent.parent / "data"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = DEFAULT_CHUNK_TOKENS
CHUNK_OVERLAP = DEFAULT_OVERLAP_TOKENS
INDEX_VERSION = 2

CHUNKS_FILE = "chunks.jsonl"
DOCUMENTS_FILE = "documents.jsonl"
EMBEDDINGS_FILE = "chunk_embeddings.npy"
MANIFEST_FILE = "index_manifest.json"

_model = None

# The source corpus is in English, while users may search in Spanish and with
# everyday wording. Expand common phrases to English terms used in the notes.
_QUERY_EXPANSIONS = {
    "dolor en el pecho": "chest pain chest discomfort thoracic pain angina",
    "dolor de pecho": "chest pain chest discomfort thoracic pain angina",
    "me duele el pecho": "chest pain chest discomfort thoracic pain angina",
    "dolor toracico": "chest pain chest discomfort thoracic pain angina",
    "opresion en el pecho": "chest tightness chest pressure chest pain",
    "falta de aire": "shortness of breath dyspnea difficulty breathing breathlessness",
    "me falta el aire": "shortness of breath dyspnea difficulty breathing breathlessness",
    "dificultad para respirar": "difficulty breathing shortness of breath dyspnea",
    "no puedo respirar": "difficulty breathing shortness of breath dyspnea",
    "respira con dificultad": "labored breathing difficulty breathing dyspnea",
    "dolor de panza": "abdominal pain stomach ache belly pain",
    "dolor de estomago": "abdominal pain stomach ache belly pain",
    "dolor de cabeza": "headache head pain cephalalgia",
    "perdida del conocimiento": "loss of consciousness syncope fainting",
    "se desmayo": "syncope fainting loss of consciousness",
    "palpitaciones": "palpitations racing heartbeat irregular heartbeat",
}


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def dataset_fingerprint(df):
    digest = hashlib.sha256()

    for row in df.itertuples(index=False):
        for column in ("description", "medical_specialty", "sample_name", "transcription"):
            digest.update(_text(getattr(row, column)).encode("utf-8"))
            digest.update(b"\x1e")

    return digest.hexdigest()


def build_index(
    df,
    model=None,
    chunk_tokens=CHUNK_TOKENS,
    overlap_tokens=CHUNK_OVERLAP,
    show_progress_bar=False,
):
    model = model or get_model()
    chunks = build_chunks(
        df,
        model.tokenizer,
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
    )

    if not chunks:
        raise ValueError("No chunks were generated from the dataset")

    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=64,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    documents = build_documents(df)

    manifest = {
        "index_version": INDEX_VERSION,
        "model": MODEL_NAME,
        "embedding_dim": int(embeddings.shape[1]),
        "chunk_tokens": int(chunk_tokens),
        "overlap_tokens": int(overlap_tokens),
        "documents": len(documents),
        "chunks": len(chunks),
        "dataset_fingerprint": dataset_fingerprint(df),
    }

    return {
        "embeddings": embeddings,
        "chunks": chunks,
        "documents": documents,
        "specialties": [chunk["specialty"] for chunk in chunks],
        "manifest": manifest,
    }


def save_index(index, data_path=DATA_PATH):
    data_path = Path(data_path)
    data_path.mkdir(parents=True, exist_ok=True)

    np.save(data_path / EMBEDDINGS_FILE, index["embeddings"])

    with open(data_path / CHUNKS_FILE, "w", encoding="utf-8") as file:
        for chunk in index["chunks"]:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    with open(data_path / DOCUMENTS_FILE, "w", encoding="utf-8") as file:
        for document in index["documents"]:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")

    with open(data_path / MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(index["manifest"], file, ensure_ascii=False, indent=2)
        file.write("\n")


def _load_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_index(data_path=DATA_PATH):
    data_path = Path(data_path)
    manifest_path = data_path / MANIFEST_FILE

    if not manifest_path.exists():
        raise FileNotFoundError(f"Index manifest not found: {manifest_path}")

    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    if manifest.get("index_version") != INDEX_VERSION:
        raise ValueError(
            f"Unsupported index version: {manifest.get('index_version')}"
        )

    chunks = _load_jsonl(data_path / CHUNKS_FILE)
    documents = _load_jsonl(data_path / DOCUMENTS_FILE)
    embeddings = np.load(data_path / EMBEDDINGS_FILE)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("Embeddings and chunks do not have the same length")

    if embeddings.shape[1] != manifest.get("embedding_dim"):
        raise ValueError("Embedding dimension does not match the manifest")

    if len(chunks) != manifest.get("chunks"):
        raise ValueError("Chunk count does not match the manifest")

    if len(documents) != manifest.get("documents"):
        raise ValueError("Document count does not match the manifest")

    return {
        "embeddings": embeddings,
        "chunks": chunks,
        "documents": documents,
        "specialties": [chunk["specialty"] for chunk in chunks],
        "manifest": manifest,
    }


def _index_is_current(index, df):
    manifest = index["manifest"]
    return (
        manifest.get("model") == MODEL_NAME
        and manifest.get("chunk_tokens") == CHUNK_TOKENS
        and manifest.get("overlap_tokens") == CHUNK_OVERLAP
        and manifest.get("dataset_fingerprint") == dataset_fingerprint(df)
    )


def get_or_build_index(df, model=None, allow_build=None):
    if allow_build is None:
        allow_build = os.getenv("ANAMNESIS_BUILD_INDEX", "1").lower() not in {
            "0",
            "false",
            "no",
        }

    try:
        index = load_index()
        if _index_is_current(index, df):
            return index

        if not allow_build:
            raise RuntimeError(
                "The index is out of date. Run `python precalculate_embeddings.py`."
            )
    except (FileNotFoundError, ValueError) as error:
        if not allow_build:
            raise RuntimeError(
                "The index is missing or invalid. "
                "Run `python precalculate_embeddings.py`."
            ) from error

    index = build_index(df, model=model)
    save_index(index)
    return index


def search_chunks(index, query, k=20, specialty=None, model=None):
    if k <= 0:
        return []

    model = model or get_model()
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    embeddings = index["embeddings"]
    candidate_indices = np.arange(len(embeddings))

    if specialty:
        candidate_indices = np.array(
            [
                i
                for i, chunk_specialty in enumerate(index["specialties"])
                if chunk_specialty == specialty
            ],
            dtype=int,
        )

    if candidate_indices.size == 0:
        return []

    similarities = embeddings[candidate_indices] @ query_embedding
    k = min(k, candidate_indices.size)

    if k < candidate_indices.size:
        top_local = np.argpartition(-similarities, k - 1)[:k]
        top_local = top_local[np.argsort(-similarities[top_local])]
    else:
        top_local = np.argsort(-similarities)

    results = []
    for local_index in top_local:
        index_position = int(candidate_indices[local_index])
        chunk = index["chunks"][index_position]
        similarity = float(similarities[local_index])

        results.append(
            {
                **chunk,
                "similarity": similarity,
                "distance": float(1 - similarity),
            }
        )

    return results


def search_documents(
    index,
    query,
    n_docs=5,
    specialty=None,
    chunks_per_doc=2,
    model=None,
):
    if n_docs <= 0:
        return []

    normalized_query = unicodedata.normalize("NFKD", query.casefold())
    normalized_query = "".join(
        char for char in normalized_query if not unicodedata.combining(char)
    )
    normalized_query = re.sub(r"[^a-z0-9]+", " ", normalized_query).strip()
    padded_query = f" {normalized_query} "
    expansions = {
        expansion
        for phrase, expansion in _QUERY_EXPANSIONS.items()
        if f" {phrase} " in padded_query
    }
    query_variants = [query]
    if expansions:
        query_variants.append(" ".join(sorted(expansions)))

    hits_by_chunk = {}
    for query_variant in query_variants:
        for hit in search_chunks(
            index,
            query_variant,
            k=max(n_docs * 10, 40),
            specialty=specialty,
            model=model,
        ):
            chunk_key = hit["chunk_id"]
            previous = hits_by_chunk.get(chunk_key)
            if previous is None or hit["similarity"] > previous["similarity"]:
                hits_by_chunk[chunk_key] = hit
    hits = sorted(
        hits_by_chunk.values(), key=lambda hit: hit["similarity"], reverse=True
    )

    grouped = {}
    for hit in hits:
        grouped.setdefault(hit["doc_id"], []).append(hit)

    results = []
    for doc_id, doc_hits in grouped.items():
        doc_hits.sort(key=lambda hit: hit["similarity"], reverse=True)
        selected_chunks = doc_hits[:chunks_per_doc]
        document = index["documents"][doc_id]
        best_chunk = selected_chunks[0]

        results.append(
            {
                "id": document["id"],
                "document": document["description"],
                "description": document["description"],
                "specialty": document["specialty"],
                "sample_name": document["sample_name"],
                "score": best_chunk["similarity"],
                "distance": best_chunk["distance"],
                "excerpt": best_chunk["text"],
                "chunks": selected_chunks,
            }
        )

    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:n_docs]


def search(collection, query, n=5, specialty=None):
    return search_documents(collection, query, n_docs=n, specialty=specialty)
