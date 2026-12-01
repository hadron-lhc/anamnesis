# 🏥 Anamnesis

> Clinical transcription analytics platform powered by NLP, semantic search and RAG.

![Anamnesis Dashboard](assets/home.png)

## 🚀 Live Demo

[anamnesis.streamlit.app](https://anamnesis.streamlit.app)

---

## What it does

Anamnesis processes real clinical transcriptions and lets you:

- **Search semantically** — find cases by meaning across full transcriptions, not just descriptions
- **Ask the assistant** — get answers grounded in real clinical cases, with cited sources
- **Explore entities** — visualize the most common diseases, medications and symptoms
- **Filter by specialty** — Surgery, Cardiology, Neurology and 37 more

---

## Screenshots

| Home                     | Search                       |
| ------------------------ | ---------------------------- |
| ![Home](assets/home.png) | ![Search](assets/search.png) |

| Ask Assistant          | Analytics                          |
| ---------------------- | ---------------------------------- |
| ![Ask](assets/ask.png) | ![Analytics](assets/analytics.png) |

---

## Architecture

```
User
 ↓
Streamlit Dashboard
 ↓                    ↓
Chunk index        Groq LLM
(NumPy cosine      (RAG answers with
 similarity)        source citations)
 ↑
Chunked transcriptions
(4966 cases, ~20k passages)
 ↑
Processed Dataset
(transcriptions + NER entities)
```

## Tech Stack

| Layer      | Technology                                                                                                 |
| ---------- | ---------------------------------------------------------------------------------------------------------- |
| Dashboard  | Streamlit                                                                                                  |
| NLP / NER  | HuggingFace Transformers (`d4data/biomedical-ner-all`)                                                     |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`)                                                                 |
| Retrieval  | NumPy cosine similarity over token-aware transcription chunks                                              |
| LLM        | Groq (`llama-3.3-70b-versatile`)                                                                           |
| Data       | [MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) — 4966 clinical transcriptions |

## Project Structure

```
anamnesis/
├── src/
│   ├── exploration.py   # EDA
│   ├── clean.py         # Data cleaning
│   ├── ner.py           # Named Entity Recognition pipeline
│   ├── chunking.py      # Token-aware transcription chunking
│   ├── embeddings.py    # Chunk index, retrieval and metadata
│   └── rag.py           # RAG pipeline with Groq and citations
├── dashboard/
│   ├── app.py           # Streamlit entry point
│   ├── custom.py        # Shared styles
│   └── pages/
│       ├── home.py
│       ├── search.py
│       ├── ask.py
│       └── analytics.py
├── data/
│   ├── processed.csv         # 4966 transcriptions + NER entities
│   ├── chunks.jsonl          # Indexed transcription passages
│   ├── documents.jsonl       # Case metadata
│   ├── chunk_embeddings.npy  # Precomputed chunk vectors
│   └── index_manifest.json   # Model, chunking and dataset fingerprint
└── .streamlit/
    └── config.toml
```

## Installation

```bash
git clone https://github.com/hadron-lhc/anamnesis
cd anamnesis
pip install -r requirements.txt
```

**Environment variables** (`.env`):

```
HF_TOKEN=your_huggingface_token
GROQ_API_KEY=your_groq_api_key
# Optional: override the default model
GROQ_MODEL=openai/gpt-oss-120b
```

For Streamlit Community Cloud, add `GROQ_API_KEY` (and optionally
`GROQ_MODEL`) under **App settings → Secrets**. The assistant defaults to
`openai/gpt-oss-120b`; choose a model that is enabled for your Groq account if
you override it. The chat displays each answer's source cases and reports
actionable messages for missing keys, invalid model IDs, authentication
problems, and rate limits.

**Run:**

```bash
streamlit run dashboard/app.py
```

> **Note**: The repository ships with the precomputed chunk index, so the dashboard
> only loads the embedding model and artifacts at startup. To regenerate the index
> after changing the dataset, run `python precalculate_embeddings.py`.

## Dataset

[MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) — 4966 real medical transcriptions
across 40 specialties. NER was applied offline to extract biomedical entities
(diseases, medications, symptoms, procedures) using `d4data/biomedical-ner-all`.

## Disclaimer

This project is for **educational and research purposes only**.
It does not constitute medical advice.
