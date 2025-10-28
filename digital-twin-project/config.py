"""Project-wide configuration for paths and model identifiers."""

from pathlib import Path


# Base directory for all project resources.
BASE_DIR = Path(__file__).resolve().parent

# Directories containing source documents for the two knowledge bases.
DATA_MEMORY_DIR = BASE_DIR / "data_memory"
DATA_PERSONALITY_DIR = BASE_DIR / "data_personality"

# Persistent ChromaDB directories.
DB_MEMORY_DIR = BASE_DIR / "vector_stores" / "memory_db"
DB_PERSONALITY_DIR = BASE_DIR / "vector_stores" / "personality_db"

# OpenAI model identifiers.
EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-4o-mini"
