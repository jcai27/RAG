"""Utilities for ingesting source data into persistent Chroma vector stores."""

import json
import shutil
from pathlib import Path
from typing import Iterable, List

from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

from config import (
    DATA_MEMORY_DIR,
    DATA_PERSONALITY_DIR,
    DB_MEMORY_DIR,
    DB_PERSONALITY_DIR,
    EMBEDDING_MODEL,
)


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _reset_persist_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


class SimpleTextSplitter:
    """Lightweight splitter for turning documents into overlapping chunks."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 200) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        text = text or ""
        length = len(text)
        chunks: List[str] = []
        start = 0
        while start < length:
            end = min(start + self.chunk_size, length)
            segment = text[start:end].strip()
            if segment:
                chunks.append(segment)
            if end >= length:
                break
            start = max(end - self.chunk_overlap, 0)
        return chunks

    def split_documents(self, documents: Iterable[Document]) -> List[Document]:
        split_docs: List[Document] = []
        for doc in documents:
            metadata = dict(doc.metadata or {})
            for chunk in self.split_text(doc.page_content):
                split_docs.append(Document(page_content=chunk, metadata=metadata))
        return split_docs


def _load_memory_documents() -> List[Document]:
    loaders: Iterable[DirectoryLoader] = (
        DirectoryLoader(str(DATA_MEMORY_DIR), glob="**/*.txt", loader_cls=TextLoader),
        DirectoryLoader(str(DATA_MEMORY_DIR), glob="**/*.md", loader_cls=TextLoader),
        DirectoryLoader(str(DATA_MEMORY_DIR), glob="**/*.pdf", loader_cls=PyPDFLoader),
    )
    documents: List[Document] = []
    for loader in loaders:
        if Path(loader.path).exists():
            documents.extend(loader.load())
    return documents


def build_memory_db() -> None:
    """Ingest long-form documents into the factual memory vector store."""
    _ensure_directory(DATA_MEMORY_DIR)
    documents = _load_memory_documents()
    if not documents:
        print(f"No memory documents found in {DATA_MEMORY_DIR}.")
        return

    text_splitter = SimpleTextSplitter(chunk_size=800, chunk_overlap=200)
    split_documents = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    _reset_persist_directory(DB_MEMORY_DIR)
    Chroma.from_documents(
        split_documents,
        embedding=embeddings,
        persist_directory=str(DB_MEMORY_DIR),
    )
    print(
        f"Memory database built with {len(split_documents)} chunks "
        f"from {len(documents)} source documents."
    )


def _load_personality_examples() -> List[Document]:
    _ensure_directory(DATA_PERSONALITY_DIR)
    documents: List[Document] = []
    for json_path in DATA_PERSONALITY_DIR.glob("*.json"):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"Skipping malformed JSON file {json_path}: {exc}")
            continue

        if not isinstance(data, list):
            print(f"Skipping {json_path}: top-level JSON must be a list.")
            continue

        for index, entry in enumerate(data):
            if not isinstance(entry, dict):
                continue
            instruction = entry.get("instruction", "").strip()
            output = entry.get("output", "").strip()
            if not instruction or not output:
                continue
            content = f"Human: {instruction}\nYou: {output}"
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": str(json_path),
                        "entry_index": index,
                        "type": "personality",
                    },
                )
            )
    return documents


def build_personality_db() -> None:
    """Ingest conversational examples into the personality vector store."""
    documents = _load_personality_examples()
    if not documents:
        print(f"No personality examples found in {DATA_PERSONALITY_DIR}.")
        return

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    _reset_persist_directory(DB_PERSONALITY_DIR)
    Chroma.from_documents(
        documents,
        embedding=embeddings,
        persist_directory=str(DB_PERSONALITY_DIR),
    )
    print(
        f"Personality database built with {len(documents)} conversational examples."
    )


def main() -> None:
    build_memory_db()
    build_personality_db()


if __name__ == "__main__":
    main()
