# -*- coding: utf-8 -*-
"""
reto_rag.py - Sistema RAG para extraer y responder desde PDFs escaneados
(Ejecutable en GitHub Actions - sin .env)
"""

import os
from langchain_community.document_loaders import PDFPlumberLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import pytesseract
from pdf2image import convert_from_path
from langchain_core.documents import Document
import shutil

# ====================================
# 🔑 OBTENER CLAVE DE OPENAI DEL ENTORNO
# ====================================
# En GitHub Actions, se inyecta desde el Secret: OPENAI_API_KEY
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise EnvironmentError(
        "❌ Variable de entorno 'OPENAI_API_KEY' no encontrada.\n"
        "→ En GitHub Actions, asegúrate de configurar el Secret 'OPENAI_API_KEY'."
    )

# =====================
# 1. EXTRACCIÓN CON OCR
# =====================
def extract_text_with_ocr(pdf_path, language='spa'):
    """
    Extrae texto de un PDF escaneado usando OCR.
    """
    print(f"🖼️  Convirtiendo {pdf_path} a imágenes...")
    images = convert_from_path(pdf_path, dpi=300)

    documents = []
    for i, image in enumerate(images):
        print(f"   → Extrayendo texto de página {i+1} con OCR...")
        text = pytesseract.image_to_string(image, lang=language)
        doc = Document(
            page_content=text.strip(),
            metadata={"source": pdf_path, "page": i + 1}
        )
        documents.append(doc)
    return documents

file_paths = [
    "Informe Medico Test 1.pdf",
    "Informe Medico Test 2.pdf"
]

docs = []
for path in file_paths:
    if not os.path.exists(path):
        print(f"❌ Archivo no encontrado: {path}")
        continue
    page_docs = extract_text_with_ocr(path, language='spa')
    docs.extend(page_docs)
    print(f"   → ✅ Extraídas {len(page_docs)} páginas de {path}.\n")

print(f"✅ Extracción completada. Se cargaron {len(docs)} páginas con OCR.")

# ==========================
# 2. DIVISIÓN EN FRAGMENTOS
# ==========================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)
splits = text_splitter.split_documents(docs)
print(f"✅ Se generaron {len(splits)} fragmentos de texto.")

# ====================
# 3. EMBEDDINGS + CHROMA
# ====================
embedding_function = OpenAIEmbeddings(model="text-embedding-ada-002", openai_api_key=openai_api_key)
print("Función de embeddings creada.")

# Limpieza previa
shutil.rmtree("./chroma_db", ignore_errors=True)

# Crear vectorstore
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embedding_function,
    persist_directory="./chroma_db",
    collection_name="mi_coleccion_1536"
)
print("✅ Base de datos vectorial creada y guardada automáticamente en './chroma_db'.")

# ===================
# 4. RECUPERADOR + LLM
# ===================
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.1, openai_api_key=openai_api_key)

template = """Eres un asistente útil y preciso. Responde la pregunta del usuario BASÁNDOTE ÚNICAMENTE en la siguiente información de contexto.
Si la respuesta no se puede derivar del contexto proporcionado, di exactamente: "No tengo suficiente información para responder eso."

Contexto:
{context}

Pregunta:
{question}

Respuesta:"""

prompt = ChatPromptTemplate.from_template(template)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n--- ¡SISTEMA RAG LISTO! ---\n")

# ===============
# 5. HACER PREGUNTAS
# ===============
preguntas = [
    "¿Cuál es el objetivo principal de este documento?",
    "¿Como debe llenarse el documento?",
    "¿Nombre del asegurado afectado?",
    "¿Antecedentes personales patológicos?",
    "¿Cómo se debe proceder en caso de una emergencia?"
]

for pregunta in preguntas:
    print(f"\nPREGUNTA: {pregunta}")
    print("RESPUESTA:")
    try:
        respuesta = rag_chain.invoke(pregunta)
        print(respuesta)
    except Exception as e:
        print(f"❌ Error: {e}")
    print("-" * 80)
