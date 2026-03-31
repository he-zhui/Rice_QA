# -*- coding: utf-8 -*-
"""
Agent 2: intent verification and correction.
"""

from __future__ import annotations

import logging
from typing import Dict, List

from .domain_knowledge import INTENT_KEYWORDS, MODULES

logger = logging.getLogger(__name__)


class ReviewAgent:
    def verify(self, question: str, initial_result: Dict, module_hint: str = "") -> Dict:
        predicted_intent = initial_result.get("intent_name", "basic_qa")
        entities = initial_result.get("entities", [])
        confidence = float(initial_result.get("confidence", 0.5))
        corrections: List[str] = []

        hint_intent = module_hint if module_hint in MODULES else ""
        text_intent = self._intent_from_text(question)

        verified_intent = predicted_intent
        if hint_intent:
            if hint_intent != predicted_intent:
                verified_intent = hint_intent
                corrections.append(f"根据模块选择将意图从{predicted_intent}修正为{hint_intent}")
        elif text_intent and text_intent != predicted_intent:
            verified_intent = text_intent
            corrections.append(f"根据关键词分布将意图从{predicted_intent}修正为{text_intent}")

        is_valid = len(corrections) == 0
        if not is_valid:
            confidence = min(0.9, confidence + 0.05)

        logger.info(
            "[Agent2] is_valid=%s verified_intent=%s corrections=%s",
            is_valid,
            verified_intent,
            corrections,
        )
        return {
            "reasoning_steps": [
                "检查用户显式模块选择",
                "检查关键词与意图的一致性",
                "输出修正建议",
            ],
            "is_valid": is_valid,
            "original_intent": predicted_intent,
            "verified_intent": verified_intent,
            "original_cypher": initial_result.get("cypher", ""),
            "verified_cypher": initial_result.get("cypher", ""),
            "corrections": corrections,
            "confidence": round(confidence, 3),
            "entities": entities,
        }

    def _intent_from_text(self, question: str) -> str:
        scores = {}
        for intent, keywords in INTENT_KEYWORDS.items():
            scores[intent] = sum(1 for kw in keywords if kw in question)
        best_intent = max(scores, key=scores.get)
        return best_intent if scores[best_intent] > 0 else ""
