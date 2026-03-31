# -*- coding: utf-8 -*-
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection
from sentence_transformers import SentenceTransformer
import json
import os

# ==================== 配置 ====================
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "rice_qa"

QA_PATH = os.path.join(os.path.dirname(__file__), "qa_data.json")

# 加载模型（中文推荐）
model = SentenceTransformer("shibing624/text2vec-base-chinese")


def connect_milvus():
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)


def create_collection():
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768),
        FieldSchema(name="question", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="answer", dtype=DataType.VARCHAR, max_length=2000),
        FieldSchema(name="variety", dtype=DataType.VARCHAR, max_length=128)
    ]

    schema = CollectionSchema(fields, description="Rice QA Vector DB")

    collection = Collection(COLLECTION_NAME, schema)
    return collection


def load_data():
    with open(QA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build():
    connect_milvus()

    if COLLECTION_NAME in Collection.list():
        Collection(COLLECTION_NAME).drop()

    collection = create_collection()

    data = load_data()

    questions = [item["question"] for item in data]
    embeddings = model.encode(questions).tolist()

    answers = [item.get("answer", "") for item in data]
    varieties = [item.get("variety_name", "") for item in data]

    collection.insert([embeddings, questions, answers, varieties])

    # 创建索引
    index_params = {
        "metric_type": "IP",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128}
    }

    collection.create_index("embedding", index_params)
    collection.load()

    print(f"✅ 向量数据库构建完成，共 {len(data)} 条数据")


if __name__ == "__main__":
    build()