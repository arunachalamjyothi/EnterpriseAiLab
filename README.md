## Day 13 - Hybrid RAG Pipeline

Implemented:
- Ollama embeddings using nomic-embed-text
- Qdrant dense retrieval
- BM25 keyword retrieval
- Parallel retrieval
- Reciprocal Rank Fusion
- Lexical baseline reranking
- Semantic Kernel answer generation
- JSON and citation reference validation

Models:
- llama3.2:1b
- nomic-embed-text

Infrastructure:
- .NET 8
- Semantic Kernel
- Qdrant
- Ollama

Note:
The current reranker is a lexical baseline.
