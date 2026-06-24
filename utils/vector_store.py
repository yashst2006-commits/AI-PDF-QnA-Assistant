import faiss
import numpy as np


class VectorStore:

    def __init__(self):
        self.index = None
        self.chunks = []

    def create_index(self, chunks, embedding_function):
        self.chunks = chunks
        embeddings = []

        for chunk in chunks:
            chunk_text = chunk["text"] if isinstance(chunk, dict) else chunk
            embeddings.append(embedding_function(chunk_text))

        embeddings = np.array(embeddings).astype("float32")
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def search(self, query_embedding, top_k=3):
        query_embedding = np.array([query_embedding]).astype("float32")
        _, indices = self.index.search(query_embedding, top_k)
        results = []

        for idx in indices[0]:
            if 0 <= idx < len(self.chunks):
                results.append(self.chunks[idx])

        return results
