# Guía de funcionamiento de Anamnesis

Este documento explica, de principio a fin, cómo funciona el proyecto: qué recibe, qué procesa, qué guarda y qué muestra al usuario. Está escrito para alguien técnico que no conoce el proyecto, sin ocultar las limitaciones reales.

---

## 1. Qué es Anamnesis y qué problema resuelve

Anamnesis es una aplicación web que permite explorar y consultar transcripciones clínicas. Toma un dataset público de ~5.000 informes médicos, extrae de ellos las entidades importantes (enfermedades, síntomas, medicamentos, procedimientos), y ofrece dos formas de acceder a esa información:

- **Búsqueda semántica:** encontrar casos por lo que significan, no por coincidencia exacta de palabras.
- **Asistente RAG:** hacer una pregunta en lenguaje natural y recibir una respuesta construida a partir de casos reales del dataset.

La app está desplegada en Streamlit Cloud y no requiere que el usuario instale nada.

La clave para entender el proyecto es separar dos mundos:

- **Pipeline offline:** trabajo pesado que se hace una sola vez (limpiar datos, ejecutar NER, calcular embeddings) y se guarda en archivos.
- **Runtime:** lo que corre cuando el usuario abre la app (leer esos archivos, buscar, llamar al LLM).

---

## 2. La idea en cinco pasos

1. **Tomar los datos:** 4.966 transcripciones médicas de MTSamples.
2. **Limpiarlos:** quitar filas sin texto y columnas que no sirven.
3. **Etiquetar entidades:** pasar un modelo NER por cada transcripción para detectar términos biomédicos.
4. **Convertir a vectores:** dividir cada transcripción en pasajes y transformar cada pasaje en un vector numérico que capture su significado.
5. **Buscar y preguntar:** comparar el vector de la consulta del usuario con los vectores de los casos, y usar los más parecidos como contexto para un LLM.

---

## 3. Los datos

El dataset es **MTSamples**, una colección pública de transcripciones médicas reales (anonimizadas). El archivo crudo es `data/mtsamples.csv` (17 MB) con estas columnas relevantes:

| Columna | Contenido |
|---|---|
| `description` | Resumen breve del caso (~133 caracteres en promedio) |
| `medical_specialty` | Especialidad médica (40 en total) |
| `sample_name` | Nombre del tipo de muestra o caso |
| `transcription` | Texto completo de la transcripción (~3.052 caracteres en promedio) |
| `keywords` | Palabras clave originales del dataset |

Después del procesamiento se agrega la columna `entities`, que guarda la lista de entidades detectadas para cada caso.

---

## 4. Paso 1: exploración y limpieza

Archivos: `src/exploration.py` y `src/clean.py`.

`exploration.py` es el análisis exploratorio. No usa notebooks: es un script que imprime las especialidades más frecuentes, estadísticas de longitud de las transcripciones y cantidad de valores nulos. Sirve para entender el dataset antes de tocarlo.

`clean.py` hace una limpieza mínima y deliberada:

- Elimina las filas donde `transcription` es nula, porque sin texto no hay nada que analizar.
- Descarta la columna `Unnamed: 0`, que es solo el índice exportado por pandas.

No se imputan valores ni se recorta texto: el NER necesita el texto real. El resultado se guarda en `data/clean.csv`.

---

## 5. Paso 2: extracción de entidades (NER)

Archivo: `src/ner.py`.

**Qué es NER:** Named Entity Recognition es una tarea de NLP que consiste en identificar y clasificar fragmentos de texto. Por ejemplo, en "el paciente tiene diabetes tipo 2 y toma metformina", un NER biomédico detecta `diabetes tipo 2` como enfermedad y `metformina` como medicamento.

**Qué modelo se usa:** `d4data/biomedical-ner-all`, un modelo BERT especializado en texto biomédico, cargado con `transformers.pipeline("ner", ...)`. Detecta 36 tipos de entidad, entre ellos `Disease_disorder`, `Medication`, `Sign_symptom`, `Diagnostic_procedure` y `Biological_structure`.

**Por qué se parte el texto en chunks:** los transformers tienen un límite de entrada (512 tokens). Las transcripciones son más largas, así que `chunk_text` las divide en bloques de 400 palabras. Cada bloque avanza 350 palabras (400 menos un solapamiento de 50), de modo que el final de un bloque se repite al inicio del siguiente. Ese solapamiento evita cortar una entidad justo en el borde.

**Cómo se limpian las detecciones:** `normalize_entities` descarta las entidades con confianza menor a 0.85 y las que tienen 2 caracteres o menos. Además convierte `score`, `start` y `end` a tipos nativos de Python (`float`/`int`), porque los tipos de NumPy no se pueden escribir directamente en CSV. Ese casteo está marcado en el código como un fix importante.

**Cómo se guarda el resultado:** `process_dataset` procesa en lotes de 500 filas y reescribe `data/processed.csv` después de cada lote. Eso funciona como checkpoint: si el proceso se corta, no se pierde todo el avance.

**Números resultantes:** 239.527 entidades en total, 23.466 únicas, sobre 4.966 casos. El promedio es de 41 entidades por caso (mediana), con un máximo de 274. Veintitrés filas quedaron sin ninguna entidad.

Esta etapa es la más costosa del proyecto: descarga un modelo de ~270 MB y procesar todo el dataset lleva varios minutos. Por eso el resultado se guarda y no se recalcula en cada arranque.

---

## 6. Paso 3: convertir casos a vectores (embeddings)

Archivos: `src/embeddings.py` y `precalculate_embeddings.py`.

**Qué es un embedding:** es una representación numérica del significado de un texto. El modelo convierte una frase en un vector de números; textos con significado parecido producen vectores cercanos. Eso permite comparar por sentido y no por letras.

**Qué modelo se usa:** `all-MiniLM-L6-v2`, de Sentence Transformers. Genera vectores de 384 dimensiones y ofrece mejor calidad semántica que el modelo L3 anterior sin cambiar la dimensión del índice.

**Qué se vectoriza:** la transcripción completa, dividida en pasajes de hasta 240 tokens con un solapamiento de 48 tokens. El chunking se hace con el tokenizer del modelo, no por palabras, para respetar el límite real de secuencia. Cada pasaje conserva su `doc_id`, `chunk_index`, especialidad y `sample_name`.

**Por qué se precalculan:** calcular 20.087 embeddings tarda varios minutos. El script `precalculate_embeddings.py` los calcula una vez y guarda:

- `data/chunks.jsonl`: pasajes indexados.
- `data/documents.jsonl`: metadatos de cada caso.
- `data/chunk_embeddings.npy`: matriz `float32` de `(n_chunks, 384)` normalizada.
- `data/index_manifest.json`: modelo, parámetros, dimensión, conteos y fingerprint del dataset.

En runtime, `load_index` valida esos archivos y `get_or_build_index` solo reconstruye si el `processed.csv` cambió.

El "índice" no es una base de datos: es un diccionario en memoria con la matriz de embeddings, los chunks, los documentos y los metadatos.

---

## 7. Paso 4: búsqueda semántica

Funciones: `search_chunks` y `search_documents` en `src/embeddings.py`.

El proceso es:

1. Convertir la consulta del usuario en un vector normalizado con el mismo modelo.
2. Si el usuario eligió una especialidad, filtrar los chunks que pertenecen a ella.
3. Calcular la **similitud coseno** con un producto punto sobre la matriz prenormalizada.
4. Ordenar los chunks de mayor a menor similitud.
5. Agrupar los chunks por `doc_id` y puntuar cada caso por su mejor pasaje.
6. Devolver los casos con sus mejores pasajes y `distance = 1 - similitud`.

La búsqueda muestra el caso, la descripción, los pasajes que mejor coinciden y la transcripción completa. Así el usuario ve evidencia concreta en lugar de solo un resumen.

**Por qué no se usa ChromaDB:** el proyecto empezó con ChromaDB, pero el deploy se rompía por conflictos de versiones y dependencias de telemetría. Para ~20.000 chunks, calcular la similitud en NumPy sigue siendo rápido y elimina esa fuente de fallos. Es una decisión de simplicidad sobre infraestructura, y es uno de los principales tradeoffs del proyecto.

---

## 8. Paso 5: el asistente RAG

Archivo: `src/rag.py`.

**Qué es RAG:** Retrieval-Augmented Generation. En vez de pedirle al LLM que responda de memoria, primero se buscan casos relevantes y se le pasan como contexto. Así la respuesta queda anclada a datos reales.

El flujo concreto es:

1. El usuario escribe una pregunta.
2. `search_documents` recupera los `n_context` casos más parecidos y hasta dos pasajes por caso.
3. `build_prompt` etiqueta cada pasaje con su caso (`[Case 123 | Cardiology | ...]`) y arma el contexto con un límite de 12.000 caracteres.
4. Se envía el prompt a Groq, que ejecuta `llama-3.3-70b-versatile`, con `temperature=0.1` y un máximo de 600 tokens de respuesta.
5. Se devuelve la respuesta y las fuentes usadas, que la UI muestra en un expander.

**Prompt actual:** exige responder solo con la evidencia provista, citar los casos como `[Case 123]` y admitir cuando no hay información suficiente. Esto reduce el riesgo de que el modelo complete huecos con información inventada.

**Slider conectado:** `n_context` ahora se pasa a `search_documents`, por lo que el slider de 3 a 10 casos sí cambia la cantidad de contexto enviada al LLM.

---

## 9. El dashboard

Archivos: `dashboard/app.py`, `dashboard/custom.py` y `dashboard/pages/`.

La app usa `st.navigation` para organizar cuatro páginas:

- **Home:** muestra métricas generales (total de transcripciones, especialidades, entidades únicas, entidades totales y promedio por caso) y un gráfico de barras con la distribución por especialidad.
- **Search:** input de consulta, filtro por especialidad, slider de cantidad de resultados (1 a 20) y resultados desplegables con especialidad, score, mejores pasajes y transcripción completa.
- **Ask Assistant:** área de texto para la pregunta, slider de contexto conectado al retrieval, advertencia de investigación y fuentes citadas.
- **Analytics:** filtros por especialidad y tipo de entidad, top-20 de entidades más frecuentes y un gráfico de torta con la distribución por tipo (los tipos con menos del 2% se agrupan como "Other").

`custom.py` inyecta CSS para fijar el ancho del sidebar y aplicar la paleta verde de la marca (`#10B981`).

Para evitar recargas, se usa `st.cache_resource` en el modelo y el índice, y `st.cache_data` en la lectura del CSV.

---

## 10. Cómo se ejecuta y se despliega

Requisitos: Python 3.11 (fijado en `.python-version` y `runtime.txt`).

```bash
pip install -r requirements.txt
```

Variables de entorno en `.env`:

```env
HF_TOKEN=...
GROQ_API_KEY=...
```

Ejecutar en local:

```bash
streamlit run dashboard/app.py
```

En producción corre en Streamlit Community Cloud, leyendo los secretos desde la configuración de la app. Los artefactos pesados (`processed.csv`, `chunks.jsonl`, `chunk_embeddings.npy` y el manifest) ya están en el repositorio, por lo que el arranque no recalcula nada.

---

## 11. Qué está entrenado y qué no

Esta es la parte que conviene decir sin ambigüedades:

- **El NER no se entrenó en este proyecto.** Se usa un modelo ya entrenado por terceros (`d4data/biomedical-ner-all`). Aquí solo se ejecuta inferencia.
- **Los embeddings no se entrenaron.** Se usa `all-MiniLM-L6-v2` preentrenado y solo se llama a `.encode()`.
- **El LLM no se entrenó.** Se consume `llama-3.3-70b-versatile` a través de la API de Groq, en modo zero-shot.

No hay código de entrenamiento, ni `Trainer`, ni `fit()`, ni función de pérdida, ni dataset etiquetado. Lo que el proyecto hace es **orquestar modelos preentrenados** en un pipeline reproducible. Eso no le quita valor: el trabajo real está en la limpieza, el chunking, la persistencia, la búsqueda y el producto.

---

## 12. Qué funciona y qué no

**Funciona:**

- El pipeline completo es reproducible y los artefactos quedan versionados.
- La búsqueda semántica responde bien para consultas cortas y descriptivas.
- El filtro por especialidad reduce el espacio de búsqueda.
- El deploy es liviano y no depende de una base vectorial.

**Limitaciones reales:**

- Las preguntas agregadas ("síntomas más comunes") siguen siendo difíciles para un RAG de top-k pasajes; para eso conviene usar la analítica de entidades o un enfoque map-reduce.
- No hay evaluación cuantitativa: no existen `recall@k`, F1 del NER ni métricas de calidad de respuesta.
- No hay tests automatizados ni CI.
- No hay reranking ni búsqueda híbrida (palabras clave + vectores).
- El prompt exige citas y evidencia, pero todavía puede alucinar; la calidad depende del retrieval.
- El repositorio es pesado porque incluye datasets e índices versionados.
- Quedan artefactos legacy (`data/chroma/`, `data/embeddings.npy`) que ya no se usan.
- No hay autenticación ni anonimización. Es aceptable con MTSamples porque es público, pero no con datos clínicos reales.

**Qué mejoraría primero:** construir un set de evaluación con `recall@k` y MRR, agregar reranking y tests antes de seguir ajustando el modelo.

---

## 13. Glosario

- **NER:** detección y clasificación de entidades nombradas en texto.
- **Token:** unidad mínima de texto que procesa un modelo; no equivale exactamente a una palabra.
- **Chunk:** fragmento en el que se parte un texto largo para poder procesarlo.
- **Overlap:** solapamiento entre chunks consecutivos para no perder información en los bordes.
- **Embedding:** vector numérico que representa el significado de un texto.
- **Similitud coseno:** medida de parecido entre dos vectores basada en el ángulo que forman.
- **RAG:** técnica que combina búsqueda de documentos con generación de texto por un LLM.
- **Inferencia:** usar un modelo ya entrenado para obtener una predicción; no modifica sus pesos.
- **Zero-shot:** pedirle a un modelo una tarea sin darle ejemplos ni entrenarlo para ella.

---

## 14. Resumen en una frase

Anamnesis limpia 4.966 transcripciones clínicas, les extrae entidades con un NER preentrenado, las convierte en vectores semánticos precalculados y expone un dashboard donde se pueden buscar casos por significado y hacer preguntas a un LLM que responde usando los casos más parecidos como contexto, sin entrenar ningún modelo propio.

---

*Guía basada en el código y el historial Git del repositorio. Última actualización: 2026-11-27.*
