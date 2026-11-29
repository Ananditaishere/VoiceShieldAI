"""
Simple RAG Pipeline (Unit IV: Retrieval-Augmented Generation)
=============================================================
Loads documents from text files, chunks them into small passages,
builds vector embeddings using TF-IDF, and retrieves relevant chunks
using Cosine Similarity to ground LLM reasoning in verified facts.
"""

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimpleRAG:
    """Lightweight vector retrieval engine for student demonstration."""

    def __init__(self, knowledge_file: str = "data/knowledge.txt"):
        self.knowledge_file = Path(knowledge_file)
        self.chunks: list[str] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = None
        self._load_and_index()

    def _load_and_index(self):
        """Read knowledge text, chunk by paragraph, and fit TF-IDF vectors."""
        if not self.knowledge_file.exists():
            return

        text = self.knowledge_file.read_text(encoding="utf-8")
        # Split text into paragraphs (chunks)
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        self.chunks = paragraphs

        if self.chunks:
            # Build embedding space
            self.tfidf_matrix = self.vectorizer.fit_transform(self.chunks)

    def search(self, query: str, top_k: int = 2) -> list[dict]:
        """Search the indexed knowledge base using Cosine Similarity."""
        if not self.chunks or self.tfidf_matrix is None:
            return []

        # Vectorize user query into the same embedding space
        query_vec = self.vectorizer.transform([query])

        # Compute cosine similarity between query and all stored document chunks
        sim_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Sort chunks by highest similarity
        top_indices = sim_scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            score = float(sim_scores[idx])
            if score > 0.05:  # Relevance threshold
                results.append({
                    "chunk": self.chunks[idx],
                    "similarity": round(score * 100, 1)  # percentage
                })

        return results

    def get_grounded_context(self, query: str) -> str:
        """Format retrieved chunks as reference context for prompting."""
        matches = self.search(query, top_k=2)
        if not matches:
            return "No specific reference documents found."
        return "\n\n".join(f"[Relevance: {m['similarity']}%] {m['chunk']}" for m in matches)
