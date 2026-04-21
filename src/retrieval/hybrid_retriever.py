import json
import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# -------------------------
# CONFIG
# -------------------------

DATA_PATH = "data/processed"
EMBEDDING_MODEL = "./models/retriever"


# -------------------------
# LOAD EVERYTHING
# -------------------------

def load_data():
    # Load chunks
    with open(f"{DATA_PATH}/chunks.json", "r") as f:
        chunks = json.load(f)

    # Load metadata
    with open(f"{DATA_PATH}/metadata.json", "r") as f:
        metadata = json.load(f)

    # Load FAISS
    index = faiss.read_index(f"{DATA_PATH}/faiss.index")

    # Load BM25
    with open(f"{DATA_PATH}/bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)

    with open(f"{DATA_PATH}/bm25_tokens.pkl", "rb") as f:
        tokenized_chunks = pickle.load(f)

    return chunks, metadata, index, bm25, tokenized_chunks


# -------------------------
# HYBRID RETRIEVER
# -------------------------

class HybridRetriever:
    def __init__(self):
        print("Loading models and indexes...")
        self.chunks, self.metadata, self.index, self.bm25, self.tokenized_chunks = load_data()
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def retrieve(self, query, top_k = 200, alpha = 0.7):
        """
        alpha = weight between BM25 and FAISS
        0 → only BM25
        1 → only FAISS
        """

        # ---------------------
        # Dense Retrieval (FAISS)
        # ---------------------
        query_embedding = self.model.encode([query]).astype("float32")
        distances, faiss_indices = self.index.search(query_embedding, top_k)

        faiss_scores = 1 / (1 + distances[0])  # convert distance → similarity

        # ---------------------
        # Sparse Retrieval (BM25)
        # ---------------------
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Normalize BM25
        bm25_scores = np.array(bm25_scores)
        bm25_scores = bm25_scores / (bm25_scores.max() + 1e-8)

        # ---------------------
        # Combine Scores
        # ---------------------
        combined_scores = {}

        # Add BM25 scores
        for i, score in enumerate(bm25_scores):
            combined_scores[i] = (1 - alpha) * score

        # Add FAISS scores
        for i, score in zip(faiss_indices[0], faiss_scores):
            combined_scores[i] = combined_scores.get(i, 0) + alpha * score

        # ---------------------
        # Rank Results
        # ---------------------
        ranked = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in ranked[:top_k]:
            results.append({
                "chunk": self.chunks[idx],
                "metadata": self.metadata[idx],
                "score": float(score)
            })

        return results


# -------------------------
# TEST
# -------------------------

if __name__ == "__main__":
    retriever = HybridRetriever()

    query = "What is machine learning?"

    results = retriever.retrieve(query, top_k=5)

    for i, r in enumerate(results):
        print(f"\nResult {i+1}")
        print(r["chunk"][:200])
        print(r["metadata"])
        print(f"Score: {r['score']}")