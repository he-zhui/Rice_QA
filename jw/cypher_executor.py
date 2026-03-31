# -*- coding: utf-8 -*-
"""
Cypher 执行器 - 简化版（不使用Neo4j）
"""
import logging

logger = logging.getLogger(__name__)


def test_connection():
    """测试 Neo4j 连接（始终返回 False，因为我们不用 Neo4j）"""
    logger.info("系统配置为不使用Neo4j知识图谱")
    return False


def execute_cypher(cypher):
    """
    执行 Cypher 查询（模拟执行，返回空结果）

    Args:
        cypher: Cypher 查询语句

    Returns:
        list: 空列表，表示无图谱数据
    """
    if cypher:
        logger.info(f"收到Cypher查询（已跳过）: {cypher[:100]}...")
    return []