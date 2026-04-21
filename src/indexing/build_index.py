import os
import json
import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


# -------------------------
# CONFIG
# -------------------------

DATA_PATH = "data/documents"
OUTPUT_PATH = "data/processed"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# -------------------------
# LOAD DOCUMENTS
# -------------------------

def load_documents():
    documents = []

    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):
            path = os.path.join(DATA_PATH, file)
            loader = PyMuPDFLoader(path)
            pages = loader.load()
            documents.extend(pages)

    return documents


# -------------------------
# CHUNKING
# -------------------------

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []
    metadata = []

    for doc in documents:
        splits = splitter.split_text(doc.page_content)

        for chunk in splits:
            chunks.append(chunk)
            metadata.append({
                "source": doc.metadata["source"],
                "page": doc.metadata["page"]
            })

    return chunks, metadata


# -------------------------
# BUILD FAISS INDEX
# -------------------------

def build_faiss(chunks, model):
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, embeddings


# -------------------------
# BUILD BM25 INDEX
# -------------------------

def build_bm25(chunks):
    tokenized_chunks = [chunk.split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25, tokenized_chunks


# -------------------------
# SAVE EVERYTHING
# -------------------------

def save_all(chunks, metadata, index, bm25, tokenized_chunks):
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Save chunks
    with open(f"{OUTPUT_PATH}/chunks.json", "w") as f:
        json.dump(chunks, f)

    # Save metadata
    with open(f"{OUTPUT_PATH}/metadata.json", "w") as f:
        json.dump(metadata, f)

    # Save FAISS
    faiss.write_index(index, f"{OUTPUT_PATH}/faiss.index")

    # Save BM25
    with open(f"{OUTPUT_PATH}/bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    with open(f"{OUTPUT_PATH}/bm25_tokens.pkl", "wb") as f:
        pickle.dump(tokenized_chunks, f)


# -------------------------
# MAIN
# -------------------------

def main():
    print("Loading documents...")
    documents = load_documents()

    print("Chunking...")
    chunks, metadata = chunk_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Building FAISS index...")
    index, _ = build_faiss(chunks, model)

    print("Building BM25 index...")
    bm25, tokenized_chunks = build_bm25(chunks)

    print("Saving everything...")
    save_all(chunks, metadata, index, bm25, tokenized_chunks)

    print("✅ Indexing complete!")


if __name__ == "__main__":
    main()