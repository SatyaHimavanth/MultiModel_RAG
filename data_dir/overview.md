# Multimodal RAG Overview

Multimodal Retrieval-Augmented Generation (RAG) combines retrieval from text and image sources.

This demo project uses:

- CLIP embeddings to represent text and images in a shared vector space.
- FAISS for nearest-neighbor retrieval.
- A generator stage to produce grounded answers from retrieved evidence.

The expected flow:

1. Ingest documents and images.
2. Embed and index both modalities.
3. Retrieve relevant chunks and image entries for a user query.
4. Generate an answer constrained by retrieved context.
