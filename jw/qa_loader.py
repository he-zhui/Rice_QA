# -*- coding: utf-8 -*-
import json
from pymilvus import *
from jw.vector_search import get_embedding
from jw.config import MILVUS_HOST, MILVUS_PORT, MILVUS_COLLECTION

# 连接
connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)


def create_collection():
    """创建Milvus集合"""
    if MILVUS_COLLECTION in list_collections():
        print("⚠️ 集合已存在")
        return Collection(MILVUS_COLLECTION)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1536),
        FieldSchema(name="question", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="answer", dtype=DataType.VARCHAR, max_length=2000)
    ]

    schema = CollectionSchema(fields)
    collection = Collection(MILVUS_COLLECTION, schema)

    print("✅ 创建集合成功")
    return collection


def insert_qa(json_file):
    """导入QA"""
    collection = Collection(MILVUS_COLLECTION)

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    embeddings, questions, answers = [], [], []

    for item in data:
        q = item.get("question", "")
        a = item.get("answer", "")

        if not q:
            continue

        emb = get_embedding(q)

        embeddings.append(emb)
        questions.append(q)
        answers.append(a)

    collection.insert([embeddings, questions, answers])
    collection.flush()

    print(f"✅ 导入 {len(questions)} 条数据")


if __name__ == "__main__":
    create_collection()
    insert_qa("jw/qa_data.json")