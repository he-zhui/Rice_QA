# -*- coding: utf-8 -*-
"""
问答服务层：
1. 三模块分流
2. 基础知识模块使用“结构化精确命中 + 混合检索”
3. 病虫害识别与用药指导保留规则能力
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from .domain_knowledge import (
    GENERAL_MEDICATION_SAFETY,
    KNOWN_DISEASES,
    KNOWN_PESTS,
    MEDICATION_GUIDANCE,
    MODULES,
    SYMPTOM_RULES,
)

logger = logging.getLogger(__name__)

SPACE_SPLIT_PATTERN = re.compile(r"(?:[\u4e00-\u9fffA-Za-z0-9]\s+){3,}[\u4e00-\u9fffA-Za-z0-9]")
TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")

GENERIC_ANSWER_PATTERNS = [
    "是水稻相关的",
    "是水稻品种",
    "水稻相关的水稻品种/术语",
]

LOW_SIGNAL_FIELDS = {"ME", "DP", "CP", "ON", "LOC", "UNKNOWN"}
HIGH_VALUE_FIELDS = {
    "栽培技术要点",
    "特征特性",
    "产量表现",
    "品种来源",
    "选育单位",
    "育种者",
    "审定编号",
}

FIELD_INTENT_RULES = [
    (
        {"分蘖", "施肥", "栽培", "管理", "播种", "移栽", "密植", "水分", "穗肥", "基肥", "育秧"},
        {"栽培技术要点"},
    ),
    (
        {"特征", "特性", "株高", "穗长", "生育期", "结实率", "千粒重", "抗性"},
        {"特征特性"},
    ),
    (
        {"来源", "亲本", "选育", "育种", "单位"},
        {"品种来源", "选育单位", "育种者"},
    ),
    (
        {"产量", "亩产"},
        {"产量表现"},
    ),
    (
        {"审定", "编号"},
        {"审定编号"},
    ),
]

FIELD_KEYWORD_RULES = [
    ({"什么品种", "品种名称"}, "品种名称"),
    ({"来源", "亲本", "系谱"}, "品种来源"),
    ({"特征", "特性", "株高", "穗长", "生育期", "结实率", "千粒重", "抗性"}, "特征特性"),
    ({"产量", "亩产"}, "产量表现"),
    ({"栽培", "管理", "施肥", "追肥", "分蘖", "播种", "移栽", "密植", "育秧"}, "栽培技术要点"),
    ({"审定", "编号"}, "审定编号"),
    ({"选育单位"}, "选育单位"),
    ({"育种者"}, "育种者"),
]

GENERAL_BASIC_GUIDANCE = [
    (
        {"分蘖", "管理"},
        "分蘖期管理要点：浅水勤灌、适时晒田控无效分蘖；根据苗情少量多次追施氮肥，并注意钾肥配合。",
    ),
    (
        {"移栽", "追肥"},
        "移栽后追肥建议：返青后根据苗情追施分蘖肥，避免一次性重施氮肥；雨后或灌水前后施肥效率更高。",
    ),
    (
        {"倒伏"},
        "倒伏常见原因：氮肥偏多、群体过密、后期灌水过深、品种抗倒性不足。可通过控氮、增钾、晒田和合理密植降低风险。",
    ),
    (
        {"特征", "指标"},
        "品种评价常看指标：生育期、株高、穗粒结构、结实率、千粒重、抗病抗倒性与产量稳定性。",
    ),
]


def _safe_text(text: str) -> str:
    text = (text or "").replace("\u00a0", " ").replace("\u3000", " ")
    return re.sub(r"\s+", " ", text).strip()


def _normalize_text(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", _safe_text(text)).lower()


def _char_ngrams(text: str, n: int = 2) -> Set[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return set()
    if len(normalized) <= n:
        return {normalized}
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def _jaccard(a: str, b: str) -> float:
    ag = _char_ngrams(a)
    bg = _char_ngrams(b)
    if not ag or not bg:
        return 0.0
    inter = len(ag & bg)
    union = len(ag | bg)
    return inter / union if union else 0.0


def _extract_keywords(text: str) -> Set[str]:
    text = _safe_text(text)
    tokens: Set[str] = set()
    for token in TOKEN_PATTERN.findall(text):
        if len(token) <= 1:
            continue
        tokens.add(token)
        # 对较长词补充前后片段，增强匹配鲁棒性
        if len(token) >= 4:
            tokens.add(token[:2])
            tokens.add(token[-2:])
    return tokens


def _keyword_overlap(query_tokens: Set[str], candidate_text: str) -> float:
    if not query_tokens:
        return 0.0
    candidate_tokens = _extract_keywords(candidate_text)
    if not candidate_tokens:
        return 0.0
    matched = len(query_tokens & candidate_tokens)
    return matched / max(len(query_tokens), 1)


class RiceQAService:
    def __init__(self) -> None:
        self.qa_data = self._load_qa_data()
        self.basic_qa_data = self._build_basic_qa_corpus(self.qa_data)
        self.variety_index, self.variety_names, self.variety_norm_pairs = self._build_variety_index(self.basic_qa_data)
        logger.info(
            "QA service ready: total_rows=%d basic_rows=%d varieties=%d",
            len(self.qa_data),
            len(self.basic_qa_data),
            len(self.variety_names),
        )

    def _load_qa_data(self) -> List[Dict]:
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
                    logger.info("QA data loaded: %d rows from %s", len(data), path)
                    return data
                if isinstance(data, dict):
                    rows = data.get("data") or data.get("qa_pairs") or []
                    logger.info("QA data loaded: %d rows from %s", len(rows), path)
                    return rows
            except Exception as exc:
                logger.warning("Failed to load QA data from %s: %s", path, exc)
        logger.warning("No QA data found, service will run with rule-based fallback only.")
        return []

    def _build_basic_qa_corpus(self, rows: List[Dict]) -> List[Dict]:
        filtered = []
        for item in rows:
            question = _safe_text(item.get("question", ""))
            answer = _safe_text(item.get("answer", ""))
            source = _safe_text(item.get("source", ""))
            field_name = _safe_text(item.get("field_name", ""))
            variety_name = _safe_text(item.get("variety_name", ""))

            if not question or not answer:
                continue

            # 过滤 BIOES 自动扩写数据，减少模板噪声干扰
            if "BIOES" in source.upper():
                continue

            # 过滤拆字严重问题（如“水 稻 芋 蝗是什么？”）
            if SPACE_SPLIT_PATTERN.search(question):
                continue

            # 过滤明显低信号字段与模板化答案
            if field_name in LOW_SIGNAL_FIELDS:
                continue
            if any(pattern in answer for pattern in GENERIC_ANSWER_PATTERNS):
                continue

            # 过滤过短问答
            if len(question) < 6 or len(answer) < 4:
                continue

            normalized = dict(item)
            normalized["question"] = question
            normalized["answer"] = answer
            normalized["source"] = source
            normalized["field_name"] = field_name
            normalized["variety_name"] = variety_name
            filtered.append(normalized)

        return filtered

    def _build_variety_index(self, rows: List[Dict]) -> Tuple[Dict[str, Dict[str, List[Dict]]], List[str], List[Tuple[str, str]]]:
        index: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
        for item in rows:
            variety = _safe_text(item.get("variety_name", ""))
            field_name = _safe_text(item.get("field_name", ""))
            if not variety or not field_name:
                continue
            index[variety][field_name].append(item)

        # 优先匹配更长品种名，减少子串误判
        variety_names = sorted(index.keys(), key=len, reverse=True)
        norm_pairs = [(_normalize_text(name), name) for name in variety_names]
        norm_pairs = [item for item in norm_pairs if item[0]]
        norm_pairs.sort(key=lambda x: len(x[0]), reverse=True)
        return dict(index), variety_names, norm_pairs

    def _detect_varieties(self, question: str, entities: List[str]) -> List[str]:
        hits = []
        text = _safe_text(question)
        for name in self.variety_names:
            if name and name in text:
                hits.append(name)
                if len(hits) >= 3:
                    break

        if len(hits) < 3:
            norm_q = _normalize_text(text)
            for norm_name, raw_name in self.variety_norm_pairs:
                if norm_name in norm_q and raw_name not in hits:
                    hits.append(raw_name)
                    if len(hits) >= 3:
                        break

        for entity in entities:
            entity = _safe_text(entity)
            if entity in self.variety_index and entity not in hits:
                hits.append(entity)
        return hits

    def _detect_target_field(self, question: str) -> str:
        text = _safe_text(question)
        for keywords, field_name in FIELD_KEYWORD_RULES:
            if any(k in text for k in keywords):
                return field_name
        preferred = self._detect_preferred_fields(text)
        if preferred:
            return sorted(preferred)[0]
        return ""

    def _pick_best_row(self, rows: List[Dict]) -> Dict:
        if not rows:
            return {}
        return max(rows, key=self._quality_factor)

    def _shorten_answer(self, answer: str, max_len: int = 220) -> str:
        text = _safe_text(answer)
        if len(text) <= max_len:
            return text
        parts = [part for part in re.split(r"(?<=[。；;])", text) if part.strip()]
        summary = ""
        for part in parts:
            if len(summary) + len(part) > max_len:
                break
            summary += part
            if len(summary) >= max_len * 0.7:
                break
        summary = summary.strip() or text[:max_len]
        if not summary.endswith("。"):
            summary += "。"
        return summary

    def _answer_generic_basic_guidance(self, question: str, target_field: str) -> str:
        text = _safe_text(question)
        if target_field != "栽培技术要点":
            return ""
        for keywords, answer in GENERAL_BASIC_GUIDANCE:
            if any(k in text for k in keywords):
                return answer
        return ""

    def _field_focus_bonus(self, question: str, field_name: str) -> float:
        text = _safe_text(question)
        bonus = 0.0

        if any(k in text for k in ["如何", "怎么", "管理", "施肥", "追肥", "分蘖", "移栽"]):
            bonus += 0.24 if field_name == "栽培技术要点" else -0.08
        if any(k in text for k in ["来源", "亲本", "选育", "育种"]):
            bonus += 0.22 if field_name in {"品种来源", "选育单位", "育种者"} else -0.06
        if any(k in text for k in ["特征", "特性", "株高", "抗性", "生育期"]):
            bonus += 0.22 if field_name == "特征特性" else -0.06
        if any(k in text for k in ["产量", "亩产"]):
            bonus += 0.22 if field_name == "产量表现" else -0.06
        if any(k in text for k in ["审定", "编号"]):
            bonus += 0.22 if field_name == "审定编号" else -0.06
        if "什么品种" in text or ("是什么" in text and "品种" in text):
            bonus += 0.2 if field_name == "品种名称" else -0.05

        return bonus

    def answer(
        self,
        question: str,
        module: str,
        intent: str,
        entities: List[str],
    ) -> Dict:
        if module == "pest_identification":
            return self._answer_pest_identification(question, entities)
        if module == "medication_guidance":
            return self._answer_medication_guidance(question, entities)
        return self._answer_basic_qa(question, entities)

    def _answer_basic_qa(self, question: str, entities: List[str]) -> Dict:
        question = _safe_text(question)
        symptom_like = any(k in question for k in ["症状", "识别", "是什么病", "病斑", "虫害", "诊断"])
        treatment_like = any(k in question for k in ["用药", "农药", "药剂", "剂量", "打什么药", "什么药", "防治", "怎么治", "如何治"])

        # 在基础模块中兜底处理病虫害和用药类问题，避免明显跑偏
        if any(e in KNOWN_DISEASES or e in KNOWN_PESTS for e in entities):
            if treatment_like:
                return self._answer_medication_guidance(question, entities)
            if symptom_like:
                return self._answer_pest_identification(question, entities)

        # 无实体时，尝试按症状规则预判目标后再分发
        if not entities and (symptom_like or treatment_like):
            target, _reason, conf = self._infer_target_from_text(question, entities)
            if target and conf >= 0.65:
                if treatment_like:
                    return self._answer_medication_guidance(question, [target])
                return self._answer_pest_identification(question, [target])

        # 常见基础概念兜底
        if "杂交水稻" in question:
            return {
                "module_id": "basic_qa",
                "module_name": MODULES["basic_qa"],
                "answer": (
                    "杂交水稻是利用水稻杂种优势培育的品种类型，"
                    "通常具有更高产量、更强抗逆性和更稳定的田间表现。"
                    "生产上常见三系法和两系法杂交组合。"
                ),
                "references": [],
                "recommend": ["杂交水稻与常规稻有什么区别？", "两系杂交稻的优势是什么？"],
            }

        target_field = self._detect_target_field(question)
        varieties = self._detect_varieties(question, entities)
        primary_variety = varieties[0] if varieties else ""

        # 品种名 + 字段优先精确命中，避免检索引入偏差
        if primary_variety:
            if not target_field and ("什么品种" in question or ("是什么" in question and "品种" in question)):
                target_field = "品种名称"
            if target_field:
                exact_rows = self.variety_index.get(primary_variety, {}).get(target_field, [])
                best_row = self._pick_best_row(exact_rows)
                if best_row:
                    answer = f"{primary_variety}的{target_field}：{self._shorten_answer(best_row['answer'])}"
                    return {
                        "module_id": "basic_qa",
                        "module_name": MODULES["basic_qa"],
                        "answer": answer,
                        "references": [
                            {
                                "question": best_row["question"],
                                "answer": best_row["answer"],
                                "score": 1.0,
                                "field_name": best_row["field_name"],
                                "source": best_row["source"],
                                "variety_name": best_row.get("variety_name", ""),
                            }
                        ],
                        "recommend": [
                            f"{primary_variety}的栽培技术要点是什么？",
                            f"{primary_variety}的特征特性是什么？",
                            f"{primary_variety}的产量表现如何？",
                        ],
                    }

        # 栽培类通用问题不给随机品种答案，优先给出通用建议
        if target_field and not primary_variety:
            generic = self._answer_generic_basic_guidance(question, target_field)
            if generic:
                return {
                    "module_id": "basic_qa",
                    "module_name": MODULES["basic_qa"],
                    "answer": f"{generic}\n若需品种级精确答案，请补充品种名（如“荃优822”）。",
                    "references": [],
                    "recommend": ["荃优822的栽培技术要点是什么？", "Y两优9918的特征特性是什么？"],
                }
            if target_field in {"品种来源", "特征特性", "产量表现", "审定编号", "选育单位", "育种者", "品种名称"}:
                return {
                    "module_id": "basic_qa",
                    "module_name": MODULES["basic_qa"],
                    "answer": "该问题属于品种级查询，请补充具体品种名后再问（例如“荃优822的品种来源是什么？”）。",
                    "references": [],
                    "recommend": ["荃优822的品种来源是什么？", "Y两优9918的审定编号是多少？"],
                }

        required_fields = {target_field} if target_field else None
        top = self._retrieve_top_qa(
            question,
            entities,
            top_k=5,
            basic_only=True,
            target_varieties=varieties or None,
            required_fields=required_fields,
        )
        if not top:
            return {
                "module_id": "basic_qa",
                "module_name": MODULES["basic_qa"],
                "answer": "当前知识库没有检索到高置信结果。请补充更具体的关键词（如品种名、栽培阶段、田间症状）。",
                "references": [],
                "recommend": ["水稻分蘖期如何管理？", "水稻移栽后多久追肥？", "某品种的特征特性是什么？"],
            }

        # 低分保护：避免把弱相关结果硬输出为“正确答案”
        low_score_threshold = 0.09 if primary_variety else 0.14
        if top[0]["score"] < low_score_threshold:
            return {
                "module_id": "basic_qa",
                "module_name": MODULES["basic_qa"],
                "answer": "已检索到候选信息，但相关性偏低。建议补充品种名或技术环节后再提问。",
                "references": top[:3],
                "recommend": ["请补充品种名", "请指定“栽培技术要点/特征特性/产量表现”等方向"],
            }

        best = top[0]
        best_variety = _safe_text(best.get("variety_name", ""))
        if best_variety and target_field and best.get("field_name") == target_field:
            answer = f"{best_variety}的{target_field}：{self._shorten_answer(best['answer'])}"
        else:
            answer = f"最相关问题：{best['question']}\n参考答案：{self._shorten_answer(best['answer'])}"

        return {
            "module_id": "basic_qa",
            "module_name": MODULES["basic_qa"],
            "answer": answer,
            "references": top[:3],
            "recommend": entities[:3] or ["请补充品种名", "请说明是来源/特征/产量/栽培哪个方向"],
        }

    def _answer_pest_identification(self, question: str, entities: List[str]) -> Dict:
        target, reason, confidence = self._infer_target_from_text(question, entities)
        if not target:
            return {
                "module_id": "pest_identification",
                "module_name": MODULES["pest_identification"],
                "answer": "暂时无法可靠识别病虫害。请补充症状细节（部位、颜色、形态、发生时期）。",
                "references": [],
                "recommend": ["叶片出现什么颜色或形状变化？", "是否有虫体或虫粪？"],
            }

        category = "病害" if target in KNOWN_DISEASES else "虫害"
        answer = (
            f"识别结果：{target}（{category}）\n"
            f"判断依据：{reason}\n"
            f"建议：先做田间复查，再结合当地植保建议制定防治方案。"
        )
        references = self._retrieve_top_qa(
            question,
            [target],
            top_k=3,
            basic_only=False,
            must_contain_entities=True,
        )
        return {
            "module_id": "pest_identification",
            "module_name": MODULES["pest_identification"],
            "answer": answer,
            "references": references,
            "recommend": [target],
            "diagnosis": {"target": target, "category": category, "confidence": confidence},
        }

    def _answer_medication_guidance(self, question: str, entities: List[str]) -> Dict:
        target, reason, _ = self._infer_target_from_text(question, entities)
        if not target:
            return {
                "module_id": "medication_guidance",
                "module_name": MODULES["medication_guidance"],
                "answer": "当前无法确定具体病虫害对象，暂不给出明确药剂方案。请先描述病害/虫害名称或关键症状。",
                "references": [],
                "recommend": ["请补充病虫害名称", "请补充发生时期和危害部位"],
                "safety": GENERAL_MEDICATION_SAFETY,
            }

        meds = MEDICATION_GUIDANCE.get(target, [])
        if not meds:
            return {
                "module_id": "medication_guidance",
                "module_name": MODULES["medication_guidance"],
                "answer": f"已识别对象为{target}，但初版知识库暂无对应药剂条目。建议咨询当地农技部门。",
                "references": [],
                "recommend": [target],
                "safety": GENERAL_MEDICATION_SAFETY,
            }

        lines = [f"识别对象：{target}", f"判断依据：{reason}", "推荐方案："]
        for idx, item in enumerate(meds, start=1):
            lines.append(
                f"{idx}. 药剂：{item['name']}；用法：{item['dosage']}；"
                f"复查/复喷：{item['interval']}；注意：{item['note']}"
            )
        lines.append("通用安全提示：")
        for idx, tip in enumerate(GENERAL_MEDICATION_SAFETY, start=1):
            lines.append(f"{idx}. {tip}")

        references = self._retrieve_top_qa(
            question,
            [target],
            top_k=3,
            basic_only=False,
            must_contain_entities=True,
        )
        return {
            "module_id": "medication_guidance",
            "module_name": MODULES["medication_guidance"],
            "answer": "\n".join(lines),
            "references": references,
            "recommend": [target],
            "medications": meds,
            "safety": GENERAL_MEDICATION_SAFETY,
        }

    def _infer_target_from_text(
        self,
        question: str,
        entities: List[str],
    ) -> Tuple[str, str, float]:
        for entity in entities:
            if entity in KNOWN_DISEASES or entity in KNOWN_PESTS:
                return entity, "由意图识别子系统抽取到明确目标实体。", 0.9

        # 近似名称匹配：处理常见错别字或异体写法，如“二化蟟”
        text = _safe_text(question)
        for target in KNOWN_DISEASES + KNOWN_PESTS:
            short = target[:-1]
            if len(short) >= 2 and short in text:
                conf = 0.68
                reason = f"根据近似名称“{short}”匹配到目标“{target}”。"
                return target, reason, conf

        for rule in SYMPTOM_RULES:
            hits = [kw for kw in rule["keywords"] if kw in question]
            if len(hits) >= 2:
                confidence = min(0.85, 0.55 + 0.1 * len(hits))
                return rule["target"], rule["reason"], confidence

        return "", "", 0.0

    def _detect_preferred_fields(self, question: str) -> Set[str]:
        preferred = set()
        for keywords, fields in FIELD_INTENT_RULES:
            if any(k in question for k in keywords):
                preferred.update(fields)
        return preferred

    def _quality_factor(self, item: Dict) -> float:
        source = _safe_text(item.get("source", ""))
        question = _safe_text(item.get("question", ""))
        answer = _safe_text(item.get("answer", ""))
        field_name = _safe_text(item.get("field_name", ""))

        score = 1.0
        if "BIOES" in source.upper():
            score -= 0.35
        if SPACE_SPLIT_PATTERN.search(question):
            score -= 0.45
        if any(pattern in answer for pattern in GENERIC_ANSWER_PATTERNS):
            score -= 0.4
        if len(answer) <= 4:
            score -= 0.25
        if len(answer) >= 30:
            score += 0.1
        if field_name in HIGH_VALUE_FIELDS:
            score += 0.1
        return max(0.15, min(score, 1.25))

    def _retrieve_top_qa(
        self,
        question: str,
        entities: List[str],
        top_k: int = 3,
        basic_only: bool = False,
        target_varieties: Optional[List[str]] = None,
        required_fields: Optional[Set[str]] = None,
        must_contain_entities: bool = False,
    ) -> List[Dict]:
        rows = self.basic_qa_data if basic_only else self.qa_data
        if not rows:
            return []

        query_tokens = _extract_keywords(question)
        preferred_fields = self._detect_preferred_fields(question)
        target_variety_set = set(target_varieties or [])

        scored = []
        for item in rows:
            cand_q = _safe_text(item.get("question", ""))
            cand_a = _safe_text(item.get("answer", ""))
            field_name = _safe_text(item.get("field_name", ""))
            variety_name = _safe_text(item.get("variety_name", ""))
            if not cand_q or not cand_a:
                continue

            if target_variety_set and variety_name and variety_name not in target_variety_set:
                continue
            if required_fields and field_name not in required_fields:
                continue
            if must_contain_entities and entities:
                if not any(ent and (ent in cand_q or ent in cand_a) for ent in entities):
                    continue

            jaccard_q = _jaccard(question, cand_q)
            jaccard_qa = _jaccard(question, f"{cand_q} {cand_a[:120]}")
            overlap = _keyword_overlap(query_tokens, f"{cand_q} {cand_a}")

            entity_bonus = 0.0
            for ent in entities:
                if ent and (ent in cand_q or ent in cand_a):
                    entity_bonus += 0.25

            field_bonus = 0.0
            if preferred_fields and field_name in preferred_fields:
                field_bonus += 0.35
            elif field_name in HIGH_VALUE_FIELDS:
                field_bonus += 0.08
            field_bonus += self._field_focus_bonus(question, field_name)

            variety_bonus = 0.0
            if target_variety_set and variety_name in target_variety_set:
                variety_bonus += 0.35

            raw_score = (
                0.45 * jaccard_q
                + 0.25 * jaccard_qa
                + 0.3 * overlap
                + entity_bonus
                + field_bonus
                + variety_bonus
            )
            final_score = raw_score * self._quality_factor(item)
            if final_score <= 0:
                continue

            scored.append(
                {
                    "question": cand_q,
                    "answer": cand_a,
                    "score": round(final_score, 4),
                    "field_name": field_name,
                    "source": _safe_text(item.get("source", "")),
                    "variety_name": variety_name,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        # 去重：同问题只保留一次
        dedup = []
        seen_q = set()
        for row in scored:
            if row["question"] in seen_q:
                continue
            seen_q.add(row["question"])
            dedup.append(row)
            if len(dedup) >= top_k:
                break
        return dedup


qa_service = RiceQAService()
