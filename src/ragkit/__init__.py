"""ragkit: retrieval-augmented question answering with built-in evaluation."""

from .documents import Chunk, Document, chunk_documents, load_documents
from .pipeline import RAGPipeline
from .retrievers import BM25Retriever, HybridRetriever, TfidfRetriever

__all__ = [
    "BM25Retriever",
    "Chunk",
    "Document",
    "HybridRetriever",
    "RAGPipeline",
    "TfidfRetriever",
    "chunk_documents",
    "load_documents",
]

__version__ = "0.1.0"
