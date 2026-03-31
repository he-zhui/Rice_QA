# -*- coding: utf-8 -*-
"""
知识图谱数据构建模块。
从问答数据和领域规则中提取实体、关系，构建内存图谱。
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from .domain_knowledge import (
    KNOWN_DISEASES,
    KNOWN_MEDICINES,
    KNOWN_PESTS,
    MEDICATION_GUIDANCE,
    SYMPTOM_RULES,
)

logger = logging.getLogger(__name__)

RELATIONS = {
    "HAS_SYMPTOM": {"name": "具有症状", "description": "病害或虫害的典型症状"},
    "HAS_TREATMENT": {"name": "推荐用药", "description": "病害或虫害对应药剂"},
    "TREATS": {"name": "可防治", "description": "药剂可防治的病害或虫害"},
    "CO_OCCUR": {"name": "共现关联", "description": "实体在问答中高频共同出现"},
}

SYMPTOM_TERMS = [
    "纺锤形病斑", "云纹状病斑", "叶片发黄", "白穗", "心叶枯死",
    "卷叶", "倒伏", "褐色斑点", "虫粪", "跳飞", "幼虫", "叶枯",
]

TREATMENT_METHOD_TERMS = [
    "喷施", "轮换用药", "雨后补喷", "低龄期施药", "安全间隔期",
    "田间监测", "合理密植", "控氮管理", "清沟排水",
]

ENTITY_LEXICON = {
    "病害": KNOWN_DISEASES,
    "虫害": KNOWN_PESTS,
    "农药": KNOWN_MEDICINES,
    "症状": SYMPTOM_TERMS,
    "防治方法": TREATMENT_METHOD_TERMS,
}


def load_qa_data() -> List[Dict]:
    """加载问答数据"""
    paths = [
        os.path.join(os.path.dirname(__file__), "qa_data.json"),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "rice_qa_pairs.json"),
    ]
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logger.info("问答数据加载成功：%d 条（%s）", len(data), path)
                return data
            if isinstance(data, dict):
                rows = data.get("data") or data.get("qa_pairs") or []
                logger.info("问答数据加载成功：%d 条（%s）", len(rows), path)
                return rows
        except Exception as exc:
            logger.warning("问答数据读取失败（%s）：%s", path, exc)
    logger.warning("未找到可用问答数据，图谱将仅使用规则知识。")
    return []


def _entity_type(name: str) -> str:
    if name in KNOWN_DISEASES:
        return "病害"
    if name in KNOWN_PESTS:
        return "虫害"
    if name in KNOWN_MEDICINES:
        return "农药"
    if name in SYMPTOM_TERMS:
        return "症状"
    if name in TREATMENT_METHOD_TERMS:
        return "防治方法"
    return "其他"


def extract_entities_from_qa(qa_data: List[Dict]) -> Dict[str, Dict]:
    """统计实体在问答中的出现频次并生成实体详情"""
    counter = defaultdict(int)
    for item in qa_data:
        text = f"{item.get('question', '')} {item.get('answer', '')}"
        for entity_type, terms in ENTITY_LEXICON.items():
            for term in terms:
                if term and term in text:
                    counter[term] += 1

    details: Dict[str, Dict] = {}
    for name, count in counter.items():
        et = _entity_type(name)
        details[name] = {
            "type": et,
            "description": f"在问答语料中出现 {count} 次",
            "occurrence": count,
        }

    return details


def extract_relations(qa_data: List[Dict]) -> List[Dict]:
    """抽取关系三元组"""
    triples: List[Dict] = []
    seen: Set[Tuple[str, str, str]] = set()

    # 1) 症状规则：病虫害 -> 症状
    for rule in SYMPTOM_RULES:
        target = rule.get("target", "").strip()
        keywords = [k.strip() for k in rule.get("keywords", []) if k.strip()]
        if not target:
            continue
        for symptom in keywords:
            key = (target, symptom, "HAS_SYMPTOM")
            if key in seen:
                continue
            seen.add(key)
            triples.append(
                {
                    "source": target,
                    "target": symptom,
                    "relation": "HAS_SYMPTOM",
                    "rel_name": RELATIONS["HAS_SYMPTOM"]["name"],
                    "weight": 1,
                }
            )

    # 2) 用药规则：病虫害 -> 药剂；药剂 -> 病虫害
    for target, meds in MEDICATION_GUIDANCE.items():
        for med in meds:
            med_name = (med.get("name") or "").strip()
            if not med_name:
                continue

            key1 = (target, med_name, "HAS_TREATMENT")
            if key1 not in seen:
                seen.add(key1)
                triples.append(
                    {
                        "source": target,
                        "target": med_name,
                        "relation": "HAS_TREATMENT",
                        "rel_name": RELATIONS["HAS_TREATMENT"]["name"],
                        "weight": 1,
                    }
                )

            key2 = (med_name, target, "TREATS")
            if key2 not in seen:
                seen.add(key2)
                triples.append(
                    {
                        "source": med_name,
                        "target": target,
                        "relation": "TREATS",
                        "rel_name": RELATIONS["TREATS"]["name"],
                        "weight": 1,
                    }
                )

    # 3) 共现关系：问答中共同出现次数较高的实体
    all_terms = KNOWN_DISEASES + KNOWN_PESTS + KNOWN_MEDICINES + SYMPTOM_TERMS
    co_occurrence: Dict[Tuple[str, str], int] = defaultdict(int)
    for item in qa_data[:8000]:
        text = f"{item.get('question', '')} {item.get('answer', '')}"
        found = [term for term in all_terms if term and term in text]
        uniq = list(dict.fromkeys(found))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = sorted([uniq[i], uniq[j]])
                co_occurrence[(a, b)] += 1

    for (a, b), cnt in co_occurrence.items():
        if cnt < 4:
            continue
        key = (a, b, "CO_OCCUR")
        if key in seen:
            continue
        seen.add(key)
        triples.append(
            {
                "source": a,
                "target": b,
                "relation": "CO_OCCUR",
                "rel_name": RELATIONS["CO_OCCUR"]["name"],
                "weight": cnt,
            }
        )

    logger.info("关系抽取完成：%d 条", len(triples))
    return triples


QA_DATA = load_qa_data()
ENTITY_DETAILS = extract_entities_from_qa(QA_DATA)
RELATION_TRIPLES = extract_relations(QA_DATA)

# 确保关系节点都在实体字典中
for triple in RELATION_TRIPLES:
    for role in ("source", "target"):
        name = triple.get(role, "")
        if not name:
            continue
        if name not in ENTITY_DETAILS:
            ENTITY_DETAILS[name] = {
                "type": _entity_type(name),
                "description": "由关系规则自动补充",
                "occurrence": 1,
            }

logger.info(
    "知识图谱初始化完成：实体 %d 个，关系 %d 条",
    len(ENTITY_DETAILS),
    len(RELATION_TRIPLES),
)
