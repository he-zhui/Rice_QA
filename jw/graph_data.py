# -*- coding: utf-8 -*-
"""
知识图谱可视化数据服务。
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List

from .knowledge_graph import ENTITY_DETAILS, RELATION_TRIPLES

logger = logging.getLogger(__name__)

NODE_COLORS = {
    "病害": "#e74c3c",
    "虫害": "#16a085",
    "农药": "#2980b9",
    "症状": "#f39c12",
    "防治方法": "#8e44ad",
    "其他": "#95a5a6",
}

EDGE_COLORS = {
    "HAS_SYMPTOM": "#f39c12",
    "HAS_TREATMENT": "#3498db",
    "TREATS": "#27ae60",
    "CO_OCCUR": "#7f8c8d",
}


def _symbol_size(occurrence: int, min_size: int = 26, max_size: int = 62) -> int:
    if occurrence <= 1:
        return min_size
    ratio = min(math.log(occurrence + 1) / math.log(300), 1.0)
    return int(min_size + (max_size - min_size) * ratio)


def get_node_categories() -> List[str]:
    """返回图谱中实际存在的节点类别"""
    categories = sorted({v.get("type", "其他") for v in ENTITY_DETAILS.values()})
    return categories or ["其他"]


def get_graph_data(max_nodes: int = 80) -> Dict[str, List[Dict]]:
    """生成 ECharts 图谱数据（节点 + 边）"""
    if not ENTITY_DETAILS:
        return {"nodes": [], "edges": []}

    # 选取出现频次较高的实体，控制前端渲染复杂度
    sorted_entities = sorted(
        ENTITY_DETAILS.items(),
        key=lambda x: x[1].get("occurrence", 0),
        reverse=True,
    )[:max_nodes]

    name_to_id: Dict[str, int] = {}
    nodes: List[Dict] = []
    for idx, (name, detail) in enumerate(sorted_entities):
        node_type = detail.get("type", "其他")
        occ = int(detail.get("occurrence", 1))
        name_to_id[name] = idx
        nodes.append(
            {
                "id": idx,
                "name": name,
                "type": node_type,
                "description": detail.get("description", ""),
                "occurrence": occ,
                "color": NODE_COLORS.get(node_type, NODE_COLORS["其他"]),
                "symbolSize": _symbol_size(occ),
            }
        )

    edges: List[Dict] = []
    edge_id = 0
    for triple in RELATION_TRIPLES:
        source_name = triple.get("source", "")
        target_name = triple.get("target", "")
        if source_name not in name_to_id or target_name not in name_to_id:
            continue

        relation = triple.get("relation", "")
        edges.append(
            {
                "id": edge_id,
                "source": name_to_id[source_name],
                "target": name_to_id[target_name],
                "name": triple.get("rel_name", relation),
                "relation": relation,
                "weight": triple.get("weight", 1),
                "color": EDGE_COLORS.get(relation, "#9ca3af"),
            }
        )
        edge_id += 1

    logger.info("图谱数据生成完成：节点 %d，边 %d", len(nodes), len(edges))
    return {"nodes": nodes, "edges": edges}


def search_graph_nodes(keyword: str, limit: int = 20) -> List[Dict]:
    """图谱节点检索"""
    kw = (keyword or "").strip()
    if not kw:
        return []

    result = []
    for name, detail in ENTITY_DETAILS.items():
        desc = detail.get("description", "")
        if kw in name or kw in desc:
            result.append(
                {
                    "name": name,
                    "type": detail.get("type", "其他"),
                    "occurrence": detail.get("occurrence", 0),
                    "description": desc,
                }
            )

    result.sort(
        key=lambda x: (x["name"] == kw, x["occurrence"]),
        reverse=True,
    )
    return result[:limit]


def get_node_relations(node_name: str) -> List[Dict]:
    """查询节点的入边和出边关系"""
    relations = []
    for triple in RELATION_TRIPLES:
        if triple.get("source") == node_name:
            relations.append(
                {
                    "direction": "出",
                    "relation": triple.get("rel_name", ""),
                    "target": triple.get("target", ""),
                    "weight": triple.get("weight", 1),
                }
            )
        elif triple.get("target") == node_name:
            relations.append(
                {
                    "direction": "入",
                    "relation": triple.get("rel_name", ""),
                    "target": triple.get("source", ""),
                    "weight": triple.get("weight", 1),
                }
            )
    return relations
