# -*- coding: utf-8 -*-
"""
Project configuration.
All sensitive fields should be provided via environment variables.
"""

from __future__ import annotations

import os

from .domain_knowledge import MODULES

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# LLM provider (optional in the first version)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "deepseek")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# Milvus (optional)
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "rice_qa")

# Embedding setup
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

# Intent settings
INTENTIONS = [
    {"id": 1, "name": "basic_qa", "description": MODULES["basic_qa"]},
    {"id": 2, "name": "pest_identification", "description": MODULES["pest_identification"]},
    {"id": 3, "name": "medication_guidance", "description": MODULES["medication_guidance"]},
]
