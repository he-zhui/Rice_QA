# -*- coding: utf-8 -*-
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "rice_qa"

model = SentenceTransformer("shibing624/text2vec-base-chinese")


class QASearch:
    def __init__(self):
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
        self.collection = Collection(COLLECTION_NAME)
        self.collection.load()

    def search(self, question, top_k=1):
        query_vec = model.encode([question]).tolist()

        results = self.collection.search(
            data=query_vec,
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["question", "answer", "variety"]
        )

        hits = results[0]

        if not hits:
            return None

        top_hit = hits[0]

        # 相似度阈值（关键）
        if top_hit.score < 0.7:
            return None

        entity = top_hit.entity

        return {
            "answer": entity.get("answer"),
            "question": entity.get("question"),
            "variety": entity.get("variety"),
            "score": top_hit.score
        }


qa_search = QASearch()
