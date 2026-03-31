# -*- coding: utf-8 -*-
"""
Dual-agent collaborator for intent recognition.
"""

from __future__ import annotations

import logging
from typing import Dict

from .agent1_intent import KnowledgeGuideAgent
from .agent2_verifier import ReviewAgent

logger = logging.getLogger(__name__)


class DualAgentCollaborator:
    def __init__(self) -> None:
        self.agent_kg = KnowledgeGuideAgent()
        self.agent_review = ReviewAgent()

    def process(self, user_question: str, module_hint: str = "") -> Dict:
        initial_result = self.agent_kg.generate(user_question, module_hint=module_hint)
        if initial_result.get("error"):
            return {
                "success": False,
                "intent": "basic_qa",
                "entities": [],
                "error": initial_result["error"],
                "confidence": 0.0,
            }

        review_result = self.agent_review.verify(
            user_question,
            initial_result,
            module_hint=module_hint,
        )

        final_intent = review_result.get("verified_intent") or initial_result.get("intent_name", "basic_qa")
        return {
            "success": True,
            "user_question": user_question,
            "intent": final_intent,
            "entities": initial_result.get("entities", []),
            "confidence": review_result.get("confidence", initial_result.get("confidence", 0.6)),
            "decision": "keep" if review_result.get("is_valid", True) else "corrected",
            "cypher": "",
            "initial_result": initial_result,
            "review_result": review_result,
            "corrections": review_result.get("corrections", []),
        }


dual_agent = DualAgentCollaborator()
