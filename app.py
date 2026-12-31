import os
import re
import time
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
POSSIBLE_DB_PATHS = [BASE_DIR / "db_faiss", BASE_DIR]

DB_PATH = next(
    (
        path
        for path in POSSIBLE_DB_PATHS
        if (path / "index.faiss").is_file()
        and (path / "index.pkl").is_file()
    ),
    None,
)

RETRIEVAL_K = 8

# IMPORTANT:
# This threshold depends on the distance strategy and the embeddings
# used when the FAISS index was created. Keep it configurable and test
# it with relevant and unrelated questions before relying on it.
MAX_DISTANCE = float(os.environ.get("RAG_MAX_DISTANCE", "1.10"))

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_CONTEXT_CHARS_PER_CHUNK = 1800
MAX_SOURCE_CHARS = 1000

FALLBACK_MESSAGE = "I don't know based on the provided documents."


# ============================================================
