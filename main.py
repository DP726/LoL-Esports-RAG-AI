
from langchain_docling.loader import DoclingLoader, ExportType
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from FlagEmbedding import FlagModel

import faiss

import numpy as np

from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
AI_API_KEY = os.getenv("AI_API_KEY")

# Configs for PDF processing
pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = False

# Converter for the PDF
converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

# Load the PDF
loader = DoclingLoader(
    file_path="lol_esports_rulebook.pdf",
    export_type=ExportType.MARKDOWN,
    converter=converter,
)

docs = loader.load()

print(f"Loaded {len(docs)} documents")

# Split document based on headers (H1, H2, H3)
header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "H1"),
        ("##", "H2"),
        ("###", "H3"),
    ],
    strip_headers=False,
)

header_chunks = []

for doc in docs:
    chunks = header_splitter.split_text(doc.page_content)
    header_chunks.extend(chunks)

# 3. Split large sections
size_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)

chunks = size_splitter.split_documents(header_chunks)

#print(f"Generated {len(final_chunks)} chunks")
#print(final_chunks)
#for i, chunk in enumerate(final_chunks):
#    print(f"\n--- Chunk {i + 1} ---")
#    print("Metadata:", chunk.metadata)
#    print(chunk.page_content[:500])

textChunks = [chunk.page_content for chunk in chunks]

# Create the model
model = FlagModel(model_name_or_path="BAAI/bge-small-en-v1.5")

embeddings = model.encode(textChunks)

print(embeddings.shape)

index = faiss.IndexFlatIP(embeddings.shape[1])

index.add(embeddings)

q_embedding = model.encode_queries(["What causes the live game to pause?"], convert_to_numpy=True)

D, I = index.search(q_embedding, 3)
res = np.array(textChunks)[I]

print(res)

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=AI_API_KEY
)

response = client.chat.completions.create(
    model="gemini-3.8-flash",
    messages=[
        {
            "role": "system",
            "content": "Answer only from the provided context. Do not use outside knowledge. If the answer is not in the context, say you don't know."
        },
        {
            "role": "user",
            "content": f"""Context:
            <context>
                {res}
            </context>

            Question:
            <question>
            What causes the live game to pause?
            </question>"""
        }
    ]
)

print(response.choices[0].message.content)