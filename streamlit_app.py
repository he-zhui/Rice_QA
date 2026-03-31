# -*- coding: utf-8 -*-
from __future__ import annotations

import streamlit as st

from jw.domain_knowledge import MODULES
from jw.dual_agent import dual_agent
from jw.qa_service import qa_service

MODULE_DESC = {
    "basic_qa": "面向品种、栽培与管理问题提供问答。",
    "pest_identification": "根据症状和田间表现进行病虫害初步识别。",
    "medication_guidance": "基于识别对象提供药剂建议与安全提示。",
}

MODULE_QUICK_QUESTIONS = {
    "basic_qa": [
        "水稻分蘖期如何管理？",
        "荃优822的品种来源是什么？",
        "Y两优9918的审定编号是多少？",
        "水稻倒伏常见原因有哪些？",
    ],
    "pest_identification": [
        "叶片出现纺锤形病斑是什么病？",
        "心叶枯死和白穗可能是哪种虫害？",
        "稻飞虱危害症状有哪些？",
        "卷叶并有虫粪可能是什么虫害？",
    ],
    "medication_guidance": [
        "稻瘟病用什么药？",
        "稻飞虱如何轮换用药？",
        "二化螟低龄期怎么用药？",
        "施药安全间隔期需要注意什么？",
    ],
}


def run_query(question: str, module: str) -> dict:
    intent_result = dual_agent.process(question, module_hint=module)
    if not intent_result.get("success"):
        return {
            "success": False,
            "answer": f"意图识别失败：{intent_result.get('error', '未知错误')}",
        }

    final_intent = intent_result["intent"]
    entities = intent_result.get("entities", [])
    module_result = qa_service.answer(
        question=question,
        module=final_intent,
        intent=final_intent,
        entities=entities,
    )
    resolved_module = module_result.get("module_id", final_intent)

    return {
        "success": True,
        "module": resolved_module,
        "module_name": module_result.get("module_name", MODULES.get(resolved_module, "")),
        "answer": module_result.get("answer", ""),
        "intent": final_intent,
        "entities": entities,
        "recommend": module_result.get("recommend", []),
        "references": module_result.get("references", []),
        "confidence": intent_result.get("confidence", 0.6),
    }


def render_history() -> None:
    history = st.session_state.get("history", [])
    for item in history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            extra = item.get("extra", "")
            if extra:
                st.caption(extra)


def append_history(role: str, content: str, extra: str = "") -> None:
    st.session_state.setdefault("history", []).append(
        {"role": role, "content": content, "extra": extra}
    )


def main() -> None:
    st.set_page_config(page_title="水稻病虫害问答系统", page_icon="🌾", layout="wide")
    st.title("水稻病虫害问答系统")

    module_ids = list(MODULES.keys())
    current_module = st.sidebar.radio(
        "选择模块",
        options=module_ids,
        index=module_ids.index(st.session_state.get("module", "basic_qa")),
        format_func=lambda x: MODULES[x],
    )
    st.session_state["module"] = current_module

    st.subheader(MODULES[current_module])
    st.caption(MODULE_DESC[current_module])

    st.write("示例问题：")
    cols = st.columns(2)
    for idx, q in enumerate(MODULE_QUICK_QUESTIONS[current_module]):
        if cols[idx % 2].button(q, key=f"quick_{current_module}_{idx}", use_container_width=True):
            st.session_state["pending_question"] = q

    render_history()

    question = st.chat_input("请输入你的问题")
    pending = st.session_state.pop("pending_question", "")
    if pending:
        question = pending

    if not question:
        return

    append_history("user", question)
    with st.chat_message("user"):
        st.markdown(question)

    with st.spinner("正在分析并生成回答..."):
        result = run_query(question, current_module)

    answer = result.get("answer", "未获取到答案")
    module_name = result.get("module_name", "")
    intent = result.get("intent", "")
    confidence = int((result.get("confidence", 0.0) or 0.0) * 100)
    meta = f"模块：{module_name} | 意图：{intent} | 置信度：{confidence}%"

    with st.chat_message("assistant"):
        st.markdown(answer)
        st.caption(meta)

        refs = result.get("references", [])
        if refs:
            with st.expander("参考候选（Top 3）"):
                for i, ref in enumerate(refs[:3], start=1):
                    question_ref = ref.get("question", "")
                    field = ref.get("field_name", "")
                    variety = ref.get("variety_name", "")
                    score = ref.get("score", "")
                    st.write(f"{i}. {question_ref}")
                    st.caption(f"字段：{field} | 品种：{variety} | 分数：{score}")

    append_history("assistant", answer, meta)


if __name__ == "__main__":
    main()
