import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    NotFoundError,
    RateLimitError,
)

from embeddings import get_or_build_index, search_documents

load_dotenv()

DATA_PATH = Path(__file__).parent.parent / "data"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
MAX_CONTEXT_CHARS = 12000


def _format_context(context_docs):
    blocks = []
    total_chars = 0

    for doc in context_docs:
        for chunk in doc.get("chunks", []):
            header = (
                f"[Case {doc['id']} | {doc['specialty']} | "
                f"{doc['sample_name']}]"
            )
            block = f"{header}\n{chunk['text']}"

            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining <= 0:
                break

            if len(block) > remaining:
                block = block[:remaining]

            blocks.append(block)
            total_chars += len(block)

        if total_chars >= MAX_CONTEXT_CHARS:
            break

    return "\n\n".join(blocks)


def build_prompt(question, context_docs):
    context = _format_context(context_docs)

    return f"""
        You are a clinical research assistant analyzing real clinical
        transcriptions. Answer in the same language as the question.

        Answer the question using only the clinical case excerpts below.
        Cite the cases you use with their identifier, for example [Caso 123].
        When asked for diagnoses or procedures, list only those explicitly
        stated in the excerpts and distinguish them from symptoms or suspicion.
        Summarize recurring findings without claiming they are representative
        of all patients unless the excerpts support that conclusion.
        If the excerpts do not contain enough evidence, say so explicitly.
        Do not invent facts, diagnoses, treatments, or dosages.
        This is for research purposes only and is not medical advice.

        Clinical case excerpts:
        {context}

        Question: {question}

        Answer:
        """


def ask(collection, question, n_context=5):
    question = (question or "").strip()
    if not question:
        raise ValueError("Escribe una pregunta para el asistente.")

    docs = search_documents(
        collection,
        question,
        n_docs=n_context,
        chunks_per_doc=2,
    )

    if not docs:
        return {
            "answer": "No relevant clinical cases were found for this question.",
            "sources": [],
        }

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GROQ_API_KEY")
        except (ImportError, FileNotFoundError):
            api_key = None
    if not api_key:
        raise RuntimeError(
            "Falta configurar GROQ_API_KEY. En Streamlit Cloud, agrégala en "
            "App settings → Secrets; en local, usa un archivo .env."
        )

    model = os.getenv("GROQ_MODEL", GROQ_MODEL)
    try:
        import streamlit as st

        model = st.secrets.get("GROQ_MODEL", model)
    except (ImportError, FileNotFoundError):
        pass

    client = Groq(api_key=api_key)
    prompt = build_prompt(question, docs)

    try:
        response = None
        attempted_models = dict.fromkeys((model, DEFAULT_GROQ_MODEL))
        for candidate_model in attempted_models:
            try:
                response = client.chat.completions.create(
                    model=candidate_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=900,
                )
                break
            except NotFoundError as error:
                if candidate_model == DEFAULT_GROQ_MODEL:
                    raise RuntimeError(
                        "Groq no reconoce el modelo configurado ni el modelo "
                        f"predeterminado ({DEFAULT_GROQ_MODEL}). Revisa el "
                        "acceso de la cuenta y el secreto GROQ_MODEL."
                    ) from error
                # An old or unavailable GROQ_MODEL may remain in deploy config;
                # retry with the current default before failing the chat.
                continue
    except AuthenticationError as error:
        raise RuntimeError(
            "Groq rechazó la clave API. Revisa GROQ_API_KEY en los secretos "
            "del deploy."
        ) from error
    except RateLimitError as error:
        raise RuntimeError(
            "Groq alcanzó el límite de uso de la cuenta. Intenta de nuevo "
            "más tarde."
        ) from error
    except APIConnectionError as error:
        raise RuntimeError(
            "No se pudo conectar con Groq. Revisa la conexión e intenta "
            "nuevamente."
        ) from error
    except APIStatusError as error:
        raise RuntimeError(
            f"Groq no pudo completar la respuesta (HTTP {error.status_code}). "
            "Intenta de nuevo más tarde."
        ) from error

    answer = response.choices[0].message.content
    sources = [
        {
            "id": doc["id"],
            "specialty": doc["specialty"],
            "sample_name": doc["sample_name"],
            "score": doc["score"],
            "excerpt": doc["excerpt"],
        }
        for doc in docs
    ]

    return {"answer": answer, "sources": sources}


def main():
    question = "What are the most common symptoms in cardiovascular patients?"
    df = pd.read_csv(DATA_PATH / "processed.csv")
    collection = get_or_build_index(df)
    result = ask(collection, question)
    print(result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print(f"- Case {source['id']} ({source['specialty']})")


if __name__ == "__main__":
    main()
