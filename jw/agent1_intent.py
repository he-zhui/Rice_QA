# -*- coding: utf-8 -*-
"""
Agent 1: intent and entity extraction.
"""

from __future__ import annotations

import logging
from typing import Dict, List

from .domain_knowledge import (
    INTENT_KEYWORDS,
    KNOWN_DISEASES,
    KNOWN_MEDICINES,
    KNOWN_PESTS,
    MODULES,
)

logger = logging.getLogger(__name__)


class KnowledgeGuideAgent:
    def __init__(self) -> None:
        self._all_entities = KNOWN_DISEASES + KNOWN_PESTS + KNOWN_MEDICINES

    def generate(self, question: str, module_hint: str = "") -> Dict:
        question = (question or "").strip()
        if not question:
            return {
                "error": "问题不能为空",
                "intent_name": "basic_qa",
                "entities": [],
                "confidence": 0.0,
            }

        intent, confidence, reason = self._predict_intent(question, module_hint)
        entities = self._extract_entities(question)

        logger.info(
            "[Agent1] intent=%s confidence=%.2f entities=%s",
            intent,
            confidence,
            entities,
        )
        return {
            "intent_name": intent,
            "intent_desc": MODULES[intent],
            "entities": entities,
            "confidence": round(confidence, 3),
            "reasoning": [reason],
            # Keep this field for compatibility with previous response format.
            "cypher": "",
        }

    def _predict_intent(self, question: str, module_hint: str) -> tuple[str, float, str]:
        scores = {}
        for intent, keywords in INTENT_KEYWORDS.items():
            hit = sum(1 for kw in keywords if kw in question)
            scores[intent] = hit

        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]

        if module_hint in MODULES:
            scores[module_hint] += 1
            if scores[module_hint] >= best_score:
                best_intent = module_hint
                best_score = scores[module_hint]

        if best_score == 0:
            return "basic_qa", 0.55, "未命中明显关键词，按基础知识查询处理。"

        confidence = min(0.95, 0.55 + 0.1 * best_score)
        return best_intent, confidence, f"命中关键词{best_score}个，判定为{MODULES[best_intent]}。"

    def _extract_entities(self, question: str) -> List[str]:
        entities = [name for name in self._all_entities if name in question]
        # Stable order and dedupe
        return list(dict.fromkeys(entities))
