"""
Package rag — Contient les 5 briques modulaires du pipeline RAG :
1. extract_text (pdf_reader.py) : lit les PDF page par page
2. chunk (chunker.py)           : découpe le texte en morceaux avec chevauchement
3. embed (embedder.py)          : transforme les textes en vecteurs numériques
4. search (vector_store.py)     : retrouve les morceaux les plus proches dans ChromaDB
5. ask_llm (llm.py)             : interroge Gemini à partir du contexte retrouvé
"""

from rag.pdf_reader import extract_text
from rag.chunker import chunk
from rag.embedder import embed, get_embedding_model
from rag.vector_store import (
    add_chunks,
    search,
    list_indexed_sources,
    get_total_chunks,
    clear_database,
)
from rag.llm import ask_llm

__all__ = [
    "extract_text",
    "chunk",
    "embed",
    "get_embedding_model",
    "add_chunks",
    "search",
    "list_indexed_sources",
    "get_total_chunks",
    "clear_database",
    "ask_llm",
]
