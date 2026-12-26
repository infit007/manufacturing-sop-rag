"""CLI wrapper for building the Shop-Floor Copilot hybrid RAG index."""

from __future__ import annotations

from app.ingestion import build_index

if __name__ == "__main__":
    build_index()
