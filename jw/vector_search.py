# -*- coding: utf-8 -*-
"""
向量检索模块 - 支持 Milvus 和本地检索（优化版）
"""

import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)

# 全局缓存
_model = None
_cached_embeddings = None
_cached_qa_data = None


def get_model():
    """延迟加载模型"""
    global _model
    if _model is None:
        logger.info("正在加载向量模型...")
        try:
            _model = SentenceTransformer("BAAI/bge-small-zh")
            logger.info("模型加载完成: BAAI/bge-small-zh")
        except:
            _model = SentenceTransformer("shibing624/text2vec-base-chinese")
            logger.info("模型加载完成: shibing624/text2vec-base-chinese")
    return _model


def load_qa_data():
    """加载问答数据"""
    paths = [
        "jw/qa_data.json",
        "qa_data.json",
        "rice_qa_pairs.json"
    ]

    for path in paths:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
                elif isinstance(data, dict) and 'data' in data:
                    return data['data']
    return []


def precompute_embeddings():
    """预计算所有问题的向量"""
    global _cached_embeddings, _cached_qa_data

    if _cached_embeddings is not None:
        return

    qa_data = load_qa_data()
    if not qa_data:
        _cached_qa_data = []
        _cached_embeddings = []
        return

    logger.info(f"预计算 {len(qa_data)} 条问答的向量...")
    model = get_model()

    questions = [item.get("question", "") for item in qa_data]
    embeddings = model.encode(questions, show_progress_bar=False)  # 关闭进度条

    _cached_qa_data = qa_data
    _cached_embeddings = embeddings

    logger.info(f"向量预计算完成")


def cosine_similarity(a, b):
    """计算余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def search_similar_qa(query, top_k=3):
    """
    本地向量检索相似问答（使用缓存）
    """
    # 确保向量已预计算
    precompute_embeddings()

    if not _cached_qa_data:
        logger.warning("无问答数据")
        return []

    try:
        model = get_model()
        query_emb = model.encode(query)

        results = []
        for i, item in enumerate(_cached_qa_data):
            emb = _cached_embeddings[i]
            sim = cosine_similarity(query_emb, emb)

            results.append({
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "score": float(sim)
            })

        results.sort(key=lambda x: x["score"], reverse=True)

        # 过滤低分结果
        filtered = [r for r in results if r["score"] > 0.6]

        return filtered[:top_k]

    except Exception as e:
        logger.error(f"向量检索失败: {e}")
        return []


def search_milvus(query, top_k=3):
    """Milvus 检索（如果可用）"""
    try:
        from pymilvus import connections, Collection
        from .config import MILVUS_HOST, MILVUS_PORT, MILVUS_COLLECTION

        connections.connect(
            host=MILVUS_HOST,
            port=MILVUS_PORT,
            timeout=3
        )
        collection = Collection(MILVUS_COLLECTION)
        collection.load()

        model = get_model()
        query_vec = model.encode(query).tolist()

        results = collection.search(
            data=[query_vec],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["question", "answer"]
        )

        hits = []
        for hit in results[0]:
            if hit.score > 0.7:
                hits.append({
                    "question": hit.entity.get("question"),
                    "answer": hit.entity.get("answer"),
                    "score": hit.score
                })

        return hits

    except Exception as e:
        logger.warning(f"Milvus检索失败，使用本地检索: {e}")
        return search_similar_qa(query, top_k)