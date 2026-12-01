import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from embeddings import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_TOKENS,
    DATA_PATH,
    MODEL_NAME,
    build_index,
    save_index,
)

df = pd.read_csv(DATA_PATH / "processed.csv")
print(f"Calculando chunks y embeddings para {len(df)} documentos...")
print(f"Modelo: {MODEL_NAME} | tokens: {CHUNK_TOKENS} | overlap: {CHUNK_OVERLAP}")

index = build_index(df, show_progress_bar=True)
save_index(index)

manifest = index["manifest"]
print(f"Documentos: {manifest['documents']}")
print(f"Chunks: {manifest['chunks']}")
print(f"Dimensión: {manifest['embedding_dim']}")
print(f"Guardado en {DATA_PATH}")
