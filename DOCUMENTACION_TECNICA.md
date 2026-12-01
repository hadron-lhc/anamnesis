# Documentación técnica de Anamnesis

Documento de referencia para entrevistas técnicas. Explica qué tecnologías usa el proyecto, cómo están implementadas, qué decisiones se tomaron y qué problemas surgieron durante el desarrollo y el despliegue.

---

## 1. Resumen ejecutivo

Anamnesis es una plataforma de analítica de transcripciones clínicas construida sobre el dataset público **MTSamples**. El sistema:

1. Limpia y procesa 4.966 transcripciones médicas.
2. Extrae entidades biomédicas con un modelo NER de HuggingFace.
3. Divide cada transcripción en pasajes y los convierte en vectores semánticos.
4. Expone un dashboard Streamlit con búsqueda semántica, un asistente RAG y analítica de entidades.

El proyecto separa claramente **pipeline offline** (`src/`) de **capa de presentación** (`dashboard/`). Los artefactos pesados (dataset procesado, embeddings) se generan una vez y se consumen en el deploy.

---

## 2. Stack tecnológico detallado

### 2.1 Lenguaje y runtime

| Tecnología | Versión | Uso concreto |
|---|---|---|
| Python | 3.11 | Runtime fijado en `.python-version` y `runtime.txt` para Streamlit Cloud |
| pip / requirements.txt | — | Gestión de dependencias sin lockfile |

### 2.2 Dependencias declaradas (`requirements.txt`)

| Paquete | Versión declarada | Rol en el proyecto | Dónde se usa |
|---|---|---|---|
| `streamlit` | `>=1.45.0` | Framework del dashboard, navegación multipágina, caché | `dashboard/` |
| `altair` | `>=5.0.0` | Gráficos nativos de Streamlit (dependencia de soporte) | Indirecto |
| `pandas` | `>=2.0.0` | Carga, limpieza y manipulación del CSV | `src/`, `dashboard/` |
| `plotly` | `>=5.0.0` | Gráficos interactivos de barras y torta | `home.py`, `analytics.py` |
| `sentence-transformers` | `>=3.0.0` | Generación de embeddings semánticos | `src/embeddings.py` |
| `transformers` | `>=4.40.0` | Pipeline NER (`pipeline("ner", ...)`) | `src/ner.py` |
| `groq` | `>=0.9.0` | Cliente del LLM para el asistente RAG | `src/rag.py` |
| `huggingface-hub` | `>=0.24.0` | Descarga del modelo NER desde el Hub | `src/ner.py` |
| `python-dotenv` | `>=1.0.0` | Carga de `.env` (`HF_TOKEN`, `GROQ_API_KEY`) | `src/rag.py`, `src/ner.py` |
| `streamlit-extras` | `>=0.4.0` | Espaciado vertical en el landing | `dashboard/pages/home.py` |
| `protobuf` | `==4.25.3` | Pin forzado para compatibilidad del deploy | Entorno |

### 2.3 Modelos de IA

| Componente | Modelo | Detalle |
|---|---|---|
| NER | `d4data/biomedical-ner-all` | Modelo BERT biomédico, 36 tipos de entidad. Ejecutado offline |
| Embeddings | `all-MiniLM-L6-v2` | 384 dimensiones. Indexa chunks de transcripción de hasta 240 tokens |
| LLM | `llama-3.3-70b-versatile` vía Groq | Generación de respuestas RAG, `max_tokens=600`, `temperature=0.1` |

### 2.4 Almacenamiento y datos

| Recurso | Formato | Tamaño | Rol |
|---|---|---|---|
| `data/mtsamples.csv` | CSV | 17 MB | Dataset crudo (4.966 filas + columna índice) |
| `data/clean.csv` | CSV | 17 MB | Dataset limpio (sin nulos en `transcription`) |
| `data/processed.csv` | CSV | 43 MB | Dataset + columna `entities` serializada con `ast.literal_eval` |
| `data/chunks.jsonl` | JSONL | 22 MB | 20.087 pasajes con offsets, especialidad y `sample_name` |
| `data/documents.jsonl` | JSONL | 1,2 MB | Metadatos por caso: descripción, especialidad y nombre de muestra |
| `data/chunk_embeddings.npy` | NumPy `.npy` | 30 MB | Matriz `float32` de `(20087, 384)` normalizada |
| `data/index_manifest.json` | JSON | <2 KB | Modelo, parámetros de chunking, dimensión, conteos y fingerprint del dataset |
| `data/chroma/` + `data/embeddings.npy` | Legacy | 32 MB | Índices históricos (ChromaDB y embeddings por descripción), ya no se usan en runtime |

---

## 3. Arquitectura y flujo de datos

```
                         PIPELINE OFFLINE
mtsamples.csv
   │  exploration.load_data()
   ▼
clean.py        dropna(transcription) + drop("Unnamed: 0")
   │
   ▼
ner.py          chunk_text() → pipeline NER → normalize_entities()
   │            guarda checkpoints cada 500 filas
   ▼
processed.csv   transcripción + lista de entidades por caso
   │
   ▼
chunking.py     tokenizer → chunks de 240 tokens con overlap 48
   │
   ▼
precalculate_embeddings.py   encode(chunks) → chunk_embeddings.npy (n_chunks, 384)
   │
   ▼
chunks.jsonl + documents.jsonl + index_manifest.json
   │
   ▼
──────────────────────── RUNTIME ────────────────────────
Streamlit (dashboard/app.py, st.navigation)
   ├── Home ......... métricas + barras por especialidad
   ├── Search ....... similitud coseno por chunk + agregación por caso
   ├── Ask .......... top-k pasajes → prompt con citas → Groq → respuesta
   └── Analytics .... top-20 entidades + torta por tipo de entidad
```

Puntos clave de la arquitectura:

- **Offline vs. online:** el NER y los embeddings se calculan una sola vez; el deploy solo carga artefactos.
- **Sin base de datos en runtime:** el índice es un diccionario en memoria con la matriz NumPy, chunks, documentos y metadatos.
- **Índice validado:** `index_manifest.json` guarda un fingerprint del dataset. Si `processed.csv` cambia, el índice se considera obsoleto.
- **Caché de Streamlit:** `st.cache_resource` para modelo/índice y `st.cache_data` para el CSV.

---

## 4. Detalle de implementación por módulo

### 4.1 `src/exploration.py`

- Carga `mtsamples.csv` con `pandas.read_csv`.
- En `main()` imprime: top-20 especialidades, estadísticas de longitud de transcripción (`describe()`) y conteo de nulos.
- No hay notebooks: el EDA es un script reproducible.

### 4.2 `src/clean.py`

- Copia el DataFrame, elimina filas con `transcription` nula y descarta la columna `Unnamed: 0`.
- Exporta `data/clean.csv`.
- Decisión: limpieza mínima y explícita, sin imputación, porque el NER necesita texto real.

### 4.3 `src/ner.py` (procesamiento pesado)

- **Singleton del modelo:** `get_ner()` cachea el pipeline en `_ner` para no recargarlo.
- **Chunking:** `chunk_text(text, chunk_size=400, overlap=50)` divide por palabras. El solapamiento evita cortar entidades entre chunks. 400 palabras queda por debajo del límite de 512 tokens del transformer.
- **Agregación:** `aggregation_strategy="first"` (inicialmente `"simple"`, cambiado para el formato final de entidades).
- **Normalización:** `normalize_entities()` filtra `score > 0.85` y longitud > 2 caracteres, y castea `score/start/end` a `float/int` nativos. Esto es crítico porque los tipos de NumPy no son serializables directamente.
- **Persistencia:** `process_dataset()` recorre en lotes de 500 y reescribe `processed.csv` como checkpoint de progreso.
- **Rendimiento:** procesar 4.966 transcripciones es costoso (modelo de ~270 MB); por eso el resultado se versiona y no se recalcula.

### 4.4 `src/chunking.py`

- `chunk_transcription(text, tokenizer, chunk_tokens=240, overlap_tokens=48)` usa el tokenizer del modelo de embeddings con `return_overflowing_tokens=True` y `stride`.
- Cada chunk guarda texto, `start_char`, `end_char` y `n_tokens`.
- `build_chunks(df, tokenizer)` agrega `chunk_id`, `doc_id`, `chunk_index`, `specialty` y `sample_name`.
- `build_documents(df)` genera los metadatos por caso.
- 240 tokens queda por debajo del máximo de 256 tokens de `all-MiniLM-L6-v2`; el overlap de 48 evita perder continuidad entre pasajes.

### 4.5 `src/embeddings.py`

- **Modelo singleton:** `get_model()` carga `all-MiniLM-L6-v2` una sola vez.
- **Índice:** `build_index(df, model=None)`:
  - Genera chunks de `df["transcription"]`.
  - Calcula embeddings normalizados de cada chunk.
  - Genera `documents` y un manifest con modelo, dimensión, parámetros de chunking, conteos y fingerprint del dataset.
- **Persistencia:** `save_index()` escribe `chunks.jsonl`, `documents.jsonl`, `chunk_embeddings.npy` e `index_manifest.json`.
- **Carga:** `load_index()` valida versión, dimensión y cantidad de chunks. `get_or_build_index(df)` compara el fingerprint y reconstruye solo si el índice no coincide.
- **Búsqueda por chunk:** `search_chunks(index, query, k=20, specialty=None)`:
  1. Codifica la query con normalización L2.
  2. Filtra chunks por especialidad si se pide.
  3. Calcula similitud coseno con producto punto sobre la matriz prenormalizada.
  4. Devuelve los `k` pasajes con `similarity` y `distance`.
- **Búsqueda por caso:** `search_documents(index, query, n_docs=5, specialty=None, chunks_per_doc=2)` agrupa los chunks por `doc_id`, puntúa cada caso por su mejor pasaje y devuelve hasta `chunks_per_doc` pasajes por caso.
- **Compatibilidad:** `search()` mantiene la firma anterior y delega en `search_documents`.
- **Decisión:** no hay base vectorial; con ~20.000 chunks de 384 dims el cálculo en memoria sigue siendo rápido y evita dependencias problemáticas.

### 4.6 `src/rag.py`

- `search_documents()` recupera `n_context` casos y hasta dos pasajes por caso.
- `_format_context()` arma el contexto, deduplica por caso y limita el total a 12.000 caracteres.
- `build_prompt(question, context_docs)` etiqueta cada bloque con `[Case ID | specialty | sample_name]` y exige citas.
- `ask(collection, question, n_context=5)`:
  1. Crea cliente `Groq` con `GROQ_API_KEY`.
  2. Recupera pasajes con `search_documents(..., n_docs=n_context)`.
  3. Llama a `llama-3.3-70b-versatile` con `temperature=0.1` y `max_tokens=600`.
  4. Devuelve `{"answer": ..., "sources": [...]}` para que la UI muestre las fuentes.
- **Prompt actual:** instruye a responder solo con la evidencia provista, citar casos como `[Case 123]` y admitir cuando no hay información suficiente. Esto reduce el riesgo de alucinación frente al prompt permisivo anterior.

### 4.7 Dashboard (`dashboard/`)

- `app.py`: `st.navigation` con cuatro `st.Page`, aplica estilos y ejecuta la página.
- `custom.py`: CSS inyectado con `st.markdown(..., unsafe_allow_html=True)`; fija sidebar a 250 px, borde teal `#10B981`, link activo teal y tipografía de navegación de 18 px.
- `pages/home.py`:
  - `@st.cache_data` para cargar y parsear entidades con `ast.literal_eval`.
  - Métricas: total de transcripciones, especialidades, entidades únicas, entidades totales y promedio por transcripción.
  - Gráfico de barras Plotly de distribución por especialidad.
- `pages/search.py`:
  - Ajusta `sys.path` **antes** de importar módulos de `src/`.
  - Precarga modelo e índice con spinner.
  - Controles: query, filtro de especialidad, slider 1–20.
  - Resultados en `st.expander` con especialidad, `sample_name`, score, descripción, mejores pasajes y transcripción completa.
- `pages/ask.py`:
  - Slider de contexto 3–10, ahora conectado a `n_context`.
  - Advertencia de uso educativo.
  - Spinner, respuesta y expander de fuentes con el pasaje usado.
- `pages/analytics.py`:
  - Filtros por especialidad y tipo de entidad.
  - Top-20 con `collections.Counter` y barras Plotly.
  - Torta por tipo de entidad agrupando en "Other" los tipos con < 2% del total.
  - Leyenda reposicionada y margen derecho ampliado.

---

## 5. Decisiones técnicas importantes

| # | Decisión | Motivo | Consecuencia |
|---|---|---|---|
| 1 | Pipeline offline y artefactos versionados | Evitar recomputar NER/embeddings en cada arranque | Deploy rápido, pero repo pesado |
| 2 | Chunking NER de 400 palabras con overlap 50 | Límite de 512 tokens del transformer y continuidad de entidades | Más llamadas al NER, entidades duplicadas posibles |
| 3 | Umbral de confianza > 0.85 y longitud > 2 | Reducir ruido y falsos positivos | Menos entidades, mayor precisión |
| 4 | Migrar de ChromaDB a NumPy | Chroma rompía el deploy por peso, versiones y telemetría | Búsqueda simple y sin dependencias, pero sin ANN ni persistencia avanzada |
| 5 | Embeddings precalculados en `.npy` | Eliminar la carga inicial costosa | Índice estático; recalcular si cambia el dataset |
| 6 | `all-MiniLM-L6-v2` con chunks de 240 tokens | Mejorar calidad semántica sin salir de 384 dimensiones | Índice más grande; requiere validar el fingerprint |
| 7 | Indexar `transcription` completa por pasajes | El RAG necesita evidencia textual, no solo resúmenes | Más chunks, más contexto y necesidad de agregación por caso |
| 8 | RAG con Groq en vez de fine-tuning | Bajo costo, sin entrenamiento, respuestas ancladas a casos | Dependencia de API externa y riesgo de alucinación |
| 9 | Prompt estricto con citas | Reducir alucinación y hacer verificable la respuesta | Respuestas más conservadoras cuando falta evidencia |
| 10 | Caché de Streamlit | Evitar recargar modelo/CSV entre interacciones | Memoria retenida por sesión |
| 11 | Entidades serializadas con `ast.literal_eval` | Mantener listas de dicts en CSV sin esquema extra | Frágil ante cambios de formato |
| 12 | Tema visual propio con CSS | Identidad visual y consistencia | Depende de `data-testid` internos de Streamlit |

---

## 6. Problemas encontrados y soluciones

### 6.1 Modelo NER pesado y lento

- **Problema:** el primer uso descarga ~270 MB y procesar todo el dataset tarda varios minutos.
- **Solución:** procesamiento offline con checkpoints cada 500 filas, persistencia en `processed.csv` y singleton del pipeline.
- **Evidencia:** commits `c58c348` (pipeline NER + dataset) y `6e46faa` (checkpointing).

### 6.2 Límite de tokens del transformer

- **Problema:** transcripciones largas superan el máximo de entrada del modelo.
- **Solución:** `chunk_text` por palabras con overlap para no perder entidades en los bordes.
- **Evidencia:** `src/ner.py:33-48`.

### 6.3 Tipos no serializables

- **Problema:** los scores y offsets devueltos por el pipeline son tipos NumPy, que fallan al escribirse en CSV.
- **Solución:** `normalize_entities()` castea explícitamente a `float`/`int`.
- **Evidencia:** comentario `# FIX IMPORTANTE` en `src/ner.py:60`.

### 6.4 Deploy roto por ChromaDB

- **Problema:** conflictos de versiones y dependencias transitivas. Se intentó fijar `chromadb==1.5.5`, luego `chromadb==0.5.0`, luego `chromadb==0.4.24`, agregar `opentelemetry-sdk<1.20.0`, `opentelemetry-exporter-otlp-proto-grpc<1.20.0` y `protobuf==4.25.3`. Aun así el deploy seguía siendo frágil y pesado.
- **Solución final:** eliminar ChromaDB del runtime y reemplazarlo por búsqueda coseno en NumPy con embeddings precalculados.
- **Evidencia:** commits `94cbcd5`, `edecd37`, `04559ee`, `27e5292`, `b34f5e5`. La secuencia muestra prueba y error explícito con versiones.

### 6.5 Tiempo de carga inicial en Streamlit

- **Problema:** cada arranque recalculaba embeddings y cargaba el modelo.
- **Solución:** índice de chunks precalculado, `@st.cache_resource` para el modelo/índice y `@st.cache_data` para el CSV.
- **Evidencia:** commits `b34f5e5` y `48900ff` ("archivo para evitar el tiempo de carga inicial").

### 6.6 Imports fallaban en el deploy

- **Problema:** `sys.path.append(...)` estaba después de los imports de `src/`, por lo que los módulos no se encontraban.
- **Solución:** mover el ajuste de `sys.path` antes de los imports en `search.py` y `ask.py`.
- **Evidencia:** commit `7a8bf9d` ("fix: mover sys.path antes de imports").

### 6.7 Caos de versiones en requirements

- **Problema:** se alternó entre versiones fijas y rangos; se incluyeron paquetes innecesarios (`streamlit-avatar`, `streamlit_faker`, `requests-cache`, etc.) y luego se limpiaron.
- **Solución:** se dejó una lista mínima con rangos `>=` y solo `protobuf` fijado.
- **Evidencia:** commits `e067a52`, `4a09f17`, `2cee145`, `8670a1b`, `94cbcd5`.

### 6.8 Cambio de criterio en el prompt RAG

- **Problema:** el prompt permisivo ("as best you can") mejoraba la cobertura pero aumentaba el riesgo de alucinación y no obligaba a citar fuentes.
- **Solución actual:** prompt estricto que exige responder solo con la evidencia provista, citar cada caso con `[Case ID]` y admitir cuando no alcanza la información.
- **Historial:** el commit `9bfbe00` había relajado el prompt; la versión actual prioriza trazabilidad y rigor.
- **Tradeoff:** respuestas más conservadoras, pero verificables.

### 6.9 Repositorio pesado

- **Problema:** se versionaron datasets, índice Chroma y embeddings antes de definir `.gitignore`; una vez trackeados, ignorarlos no los saca del historial.
- **Solución parcial:** `.gitignore` posterior para `data/mtsamples.csv` y `data/clean.csv`, pero siguen trackeados.
- **Evidencia:** commit inicial `bedcd97` y `6e46faa`.

---

## 7. Métricas del dataset y del procesamiento

- **Filas:** 4.966 transcripciones.
- **Especialidades:** 40.
- **Longitud media de transcripción:** 3.052 caracteres.
- **Longitud media de descripción:** 133 caracteres.
- **Entidades totales:** 239.527.
- **Entidades únicas:** 23.466.
- **Tipos de entidad:** 36.
- **Entidades por caso:** mediana 41, máximo 274; 23 filas sin entidades.
- **Embeddings:** matriz `(4966, 384)` en `float32`, 7,3 MB.

### Top especialidades

| Especialidad | Casos |
|---|---|
| Surgery | 1.088 |
| Consult - History and Phy. | 516 |
| Cardiovascular / Pulmonary | 371 |
| Orthopedic | 355 |
| Radiology | 273 |
| General Medicine | 259 |
| Gastroenterology | 224 |
| Neurology | 223 |
| SOAP / Chart / Progress Notes | 166 |
| Urology | 156 |

### Distribución por tipo de entidad

| Tipo | Frecuencia |
|---|---|
| Biological_structure | 50.323 |
| Sign_symptom | 37.322 |
| Therapeutic_procedure | 26.952 |
| Detailed_description | 26.189 |
| Diagnostic_procedure | 26.167 |
| Medication | 13.666 |
| Lab_value | 13.530 |
| Disease_disorder | 6.156 |
| Clinical_event | 5.469 |
| Dosage | 5.278 |

### Entidades más frecuentes

`normal` (3.418), `pain` (3.296), `incision` (1.668), `right` (1.564), `chest` (1.512), `left` (1.264), `mild` (1.213), `female` (1.131), `prepped` (1.018), `catheter` (901).

---

## 8. Limitaciones y deuda técnica

1. **Preguntas agregadas.** El retrieval top-k por pasajes responde bien a consultas concretas, pero preguntas como "síntomas más comunes" requieren agregación sobre muchos casos o usar la analítica de entidades.
2. **Sin evaluación cuantitativa.** No hay `recall@k`, MRR ni evaluación de respuestas.
3. **Sin reranking ni búsqueda híbrida** (BM25 + vectores).
4. **Riesgo residual de alucinación** aunque el prompt exige citas y evidencia.
5. **Sin tests, CI, Docker ni manejo avanzado de errores** de la API de Groq. La UI captura excepciones, pero no hay reintentos ni timeouts explícitos.
6. **Sin autenticación ni anonimización.** Aceptable con MTSamples público, no con datos reales.
7. **Repo pesado** por artefactos versionados (`processed.csv`, chunks y embeddings).
8. **Dependencias sin lockfile**, lo que puede romper builds futuros.
9. **Artefactos legacy** (`data/chroma/`, `data/embeddings.npy`) todavía presentes en el repo.
10. **Duplicación de contexto** cuando dos chunks solapados del mismo caso entran juntos al prompt.

---

## 9. Cómo ejecutar

```bash
git clone git@github.com:hadron-lhc/anamnesis.git
cd anamnesis
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Variables de entorno en `.env`:

```env
HF_TOKEN=...
GROQ_API_KEY=...
```

Ejecutar dashboard:

```bash
streamlit run dashboard/app.py
```

Recalcular artefactos (opcional):

```bash
python src/ner.py                  # regenera data/processed.csv
python precalculate_embeddings.py  # regenera chunks y chunk_embeddings.npy
```

---

## 10. Cronología de commits relevantes

| Fecha | Commit | Hito |
|---|---|---|
| 2026-03-22 | `bedcd97` | Primer commit: EDA y limpieza |
| 2026-03-22 | `9d7a1e8` | Prueba inicial de modelos y datasets |
| 2026-03-23 | `c58c348` | Pipeline NER + `processed.csv` |
| 2026-03-24 | `6e46faa` | Checkpointing y ajustes de NER |
| 2026-03-25 | `8541ae0` | Primer índice de embeddings (ChromaDB) |
| 2026-03-25 | `b2e4804` | Pipeline RAG con Groq |
| 2026-03-26 | `71dd6c2` | Inicio del dashboard |
| 2026-03-27 | `fb246a2` | Páginas y sidebar custom |
| 2026-03-28 | `8670a1b` | Versiones fijas en requirements |
| 2026-03-28 | `5ce762e` / `0b141e9` | Python 3.11 para deploy |
| 2026-03-28 | `4afa0ef` | Índice Chroma para acelerar deploy |
| 2026-03-28 | `9bfbe00` | Prompt RAG más permisivo |
| 2026-03-28 | `1c4c353` | README final |
| 2026-04-28 | `94cbcd5`–`04559ee` | Iteraciones de versiones por deploy |
| 2026-04-28 | `27e5292` | Migración de ChromaDB a NumPy |
| 2026-04-28 | `b34f5e5` | Embeddings precalculados y modelo L3 |
| 2026-04-28 | `7a8bf9d` | Fix de `sys.path` antes de imports |
| 2026-05-01 | `48900ff` | Script de precálculo para evitar carga inicial |

---

## 11. Puntos para defender en una entrevista técnica

- **Simplicidad sobre infraestructura:** con 5.000 documentos, una matriz NumPy es más rápida y robusta que un vector DB, y elimina una fuente de fallos de deploy.
- **Separación offline/online:** el trabajo costoso se paga una vez; el runtime solo lee artefactos.
- **Decisiones empíricas:** la secuencia de commits muestra intentos concretos de resolver el deploy, no una elección teórica.
- **Conciencia del tradeoff:** se mejoró el rigor indexando la transcripción completa por pasajes y exigiendo citas, a costa de un índice más grande y prompts más largos.
- **Próximos pasos claros:** agregar evaluación cuantitativa, reranking, búsqueda híbrida y tests de integración.

---

*Documento generado a partir del código y del historial Git del repositorio. Última actualización: 2026-11-27.*
