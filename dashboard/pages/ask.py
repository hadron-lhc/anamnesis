import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "src"))

from custom import apply_custom_styles  # noqa: E402
from embeddings import get_or_build_index  # noqa: E402
from rag import ask  # noqa: E402

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data"


def _safe_error_message(error):
    message = str(error).strip() or "Sin detalle adicional."
    message = re.sub(r"gsk_[A-Za-z0-9_-]+", "gsk_[REDACTED]", message)
    message = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", message, flags=re.I)
    return f"{type(error).__name__}: {message[:500]}"

apply_custom_styles()
st.set_page_config(page_title="Asistente", layout="wide")
st.title("🤖 Asistente de investigación clínica")
st.markdown(
    "Consulta las transcripciones disponibles. Cada respuesta se basa en "
    "fragmentos recuperados del conjunto de datos e incluye sus casos fuente."
)
st.warning(
    "Herramienta para investigación. No constituye consejo médico ni sirve "
    "para tomar decisiones sobre la atención de pacientes."
)


@st.cache_resource
def load_collection():
    df = pd.read_csv(DATA_PATH / "processed.csv")
    return get_or_build_index(df)


with st.spinner("Cargando transcripciones e índice de búsqueda..."):
    collection = load_collection()

n_context = st.slider(
    "Casos que se usarán como contexto", min_value=3, max_value=10, value=5
)

if "assistant_messages" not in st.session_state:
    st.session_state.assistant_messages = []

for message in st.session_state.assistant_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Casos fuente"):
                for source in message["sources"]:
                    st.markdown(
                        f"**Caso {source['id']}** — {source['specialty']} — "
                        f"{source['sample_name']} · relevancia "
                        f"{source['score']:.3f}"
                    )
                    st.caption(source["excerpt"])

question = st.chat_input("Escribe tu pregunta sobre las transcripciones")
if question:
    st.session_state.assistant_messages.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Buscando casos relevantes y redactando la respuesta..."):
            try:
                result = ask(collection, question, n_context=n_context)
            except (RuntimeError, ValueError) as error:
                st.error(str(error))
            except Exception as error:
                st.error(
                    "No se pudo completar la consulta. Detalle técnico: "
                    f"{_safe_error_message(error)}"
                )
            else:
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Casos fuente"):
                        for source in result["sources"]:
                            st.markdown(
                                f"**Caso {source['id']}** — {source['specialty']} — "
                                f"{source['sample_name']} · relevancia "
                                f"{source['score']:.3f}"
                            )
                            st.caption(source["excerpt"])
                st.session_state.assistant_messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )

if st.session_state.assistant_messages and st.button("Nueva conversación"):
    st.session_state.assistant_messages = []
    st.rerun()
