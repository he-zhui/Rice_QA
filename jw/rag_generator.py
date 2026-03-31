# -*- coding: utf-8 -*-
"""
RAG答案生成（DeepSeek版本）
"""

from openai import OpenAI
from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
import logging

logger = logging.getLogger(__name__)

# 初始化 DeepSeek 客户端
client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)


def generate_rag_answer(question, kg_data=None, qa_data=None):
    """
    RAG融合生成答案

    Args:
        question: 用户问题
        kg_data: 知识图谱查询结果
        qa_data: 向量检索问答结果

    Returns:
        str: 生成的答案
    """

    # ================= 构造上下文 =================
    context_parts = []

    if kg_data and len(kg_data) > 0:
        context_parts.append("【知识图谱信息】")
        for item in kg_data:
            if isinstance(item, dict):
                for key, value in item.items():
                    context_parts.append(f"- {key}: {value}")
            else:
                context_parts.append(f"- {item}")
        context_parts.append("")

    if qa_data and len(qa_data) > 0:
        context_parts.append("【相似问答参考】")
        for i, qa in enumerate(qa_data[:3]):
            context_parts.append(f"参考{i + 1}:")
            context_parts.append(f"  问题: {qa.get('question', '')}")
            context_parts.append(f"  答案: {qa.get('answer', '')}")
            context_parts.append("")

    context = "\n".join(context_parts) if context_parts else "暂无相关参考信息"

    # ================= Prompt =================
    prompt = f"""你是水稻病虫害防治专家，请基于以下参考信息回答用户问题。

{context}

【用户问题】
{question}

【回答要求】
1. 优先使用知识图谱中的权威信息
2. 如果参考信息充分，直接整合回答
3. 如果信息不足，结合你的专业知识补充，但要说明
4. 回答要通俗易懂，农民能理解
5. 涉及农药使用时，提醒注意事项
6. 回答结构清晰，分点说明

请开始回答："""

    try:
        # ================= 调用 DeepSeek =================
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "你是水稻病虫害防治专家，回答专业、准确、通俗易懂。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1024
        )

        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"RAG生成失败: {e}")
        return f"抱歉，生成答案时出现错误。您可以尝试重新提问。\n错误信息: {str(e)}"