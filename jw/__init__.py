# jw/__init__.py
"""
JW 模块 - 双智能体水稻问答系统
"""

from .dual_agent import dual_agent, DualAgentCollaborator
from .agent1_intent import KnowledgeGuideAgent
from .agent2_verifier import ReviewAgent

__all__ = [
    'dual_agent',
    'DualAgentCollaborator',
    'KnowledgeGuideAgent',
    'ReviewAgent'
]