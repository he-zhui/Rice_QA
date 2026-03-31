# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from collections import defaultdict

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from jw.graph_data import (
    get_graph_data,
    get_node_categories,
    get_node_relations,
    search_graph_nodes,
)


@st.cache_data(show_spinner=False)
def load_graph(max_nodes: int) -> dict:
    return get_graph_data(max_nodes=max_nodes)


def filter_graph(raw: dict, selected_types: list[str]) -> tuple[list[dict], list[dict]]:
    nodes = [n for n in raw.get("nodes", []) if n.get("type", "其他") in selected_types]
    node_ids = {n.get("id") for n in nodes}
    edges = [
        e
        for e in raw.get("edges", [])
        if e.get("source") in node_ids and e.get("target") in node_ids
    ]
    return nodes, edges


def build_plot(nodes: list[dict], edges: list[dict]) -> tuple[go.Figure, dict[str, str]]:
    graph = nx.Graph()
    id_to_name: dict[str, str] = {}
    id_to_type: dict[str, str] = {}
    id_to_occurrence: dict[str, int] = {}
    id_to_color: dict[str, str] = {}
    id_to_size: dict[str, int] = {}

    for node in nodes:
        node_id = str(node.get("id"))
        graph.add_node(node_id)
        id_to_name[node_id] = node.get("name", "")
        id_to_type[node_id] = node.get("type", "其他")
        id_to_occurrence[node_id] = int(node.get("occurrence", 1))
        id_to_color[node_id] = node.get("color", "#95a5a6")
        id_to_size[node_id] = int(node.get("symbolSize", 24))

    edge_groups: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for edge in edges:
        src = str(edge.get("source"))
        dst = str(edge.get("target"))
        if src not in graph.nodes or dst not in graph.nodes:
            continue
        graph.add_edge(src, dst)
        relation = edge.get("relation", "REL")
        edge_color = edge.get("color", "#9ca3af")
        edge_groups[relation].append((src, dst, edge_color))

    if graph.number_of_nodes() == 0:
        return go.Figure(), id_to_name

    k = min(0.95, 1.8 / max(6, math.sqrt(graph.number_of_nodes())))
    pos = nx.spring_layout(graph, k=k, iterations=80, seed=42)

    traces: list[go.Scatter] = []
    for relation, rel_edges in edge_groups.items():
        x, y = [], []
        color = rel_edges[0][2] if rel_edges else "#9ca3af"
        for src, dst, _ in rel_edges:
            x0, y0 = pos[src]
            x1, y1 = pos[dst]
            x.extend([x0, x1, None])
            y.extend([y0, y1, None])
        traces.append(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line={"width": 1.2, "color": color},
                hoverinfo="none",
                name=relation,
                showlegend=True,
            )
        )

    node_x, node_y, node_text, node_name, node_type = [], [], [], [], []
    node_color, node_size = [], []
    for node_id in graph.nodes:
        x, y = pos[node_id]
        node_x.append(x)
        node_y.append(y)
        node_name.append(id_to_name[node_id])
        node_type.append(id_to_type[node_id])
        node_color.append(id_to_color[node_id])
        node_size.append(id_to_size[node_id])
        node_text.append(
            f"{id_to_name[node_id]}<br>类型：{id_to_type[node_id]}<br>出现频次：{id_to_occurrence[node_id]}"
        )

    traces.append(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_name,
            textposition="top center",
            marker={
                "size": node_size,
                "color": node_color,
                "line": {"width": 1.0, "color": "#ffffff"},
                "opacity": 0.92,
            },
            customdata=node_name,
            hovertext=node_text,
            hoverinfo="text",
            name="实体节点",
            showlegend=True,
        )
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        margin={"l": 12, "r": 12, "t": 8, "b": 8},
        showlegend=True,
        legend={"orientation": "h"},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        dragmode="pan",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig, id_to_name


def render_node_detail(node_name: str) -> None:
    st.subheader("节点详情")
    st.write(f"当前节点：`{node_name}`")

    relations = get_node_relations(node_name)
    if not relations:
        st.info("该节点暂无关系数据。")
        return

    out_count = sum(1 for r in relations if r.get("direction") == "出")
    in_count = sum(1 for r in relations if r.get("direction") == "入")
    st.caption(f"关系总数：{len(relations)}（出 {out_count} / 入 {in_count}）")

    show_limit = st.slider("展示关系数量", 10, 120, 30, 5, key="kg_relation_limit")
    for idx, rel in enumerate(relations[:show_limit], start=1):
        st.write(
            f"{idx}. {rel.get('direction', '')} | {rel.get('relation', '')} | {rel.get('target', '')} | 权重：{rel.get('weight', 1)}"
        )


def main() -> None:
    st.set_page_config(page_title="知识图谱", page_icon="🌾", layout="wide")
    st.title("水稻知识图谱")
    st.caption("基于问答知识与领域规则构建。可筛选节点类型并检索实体查看关系。")

    with st.sidebar:
        st.header("图谱参数")
        max_nodes = st.slider("最大节点数", 30, 220, 90, 10)
        categories = get_node_categories()
        selected_types = st.multiselect("节点类型筛选", options=categories, default=categories)

    raw = load_graph(max_nodes=max_nodes)
    nodes, edges = filter_graph(raw, selected_types or categories)
    if not nodes:
        st.warning("当前筛选条件下没有可展示的节点，请调整筛选。")
        return

    col_graph, col_detail = st.columns([2.2, 1.2])
    with col_graph:
        st.caption(f"图谱规模：节点 {len(nodes)} / 关系 {len(edges)}")
        fig, _id_to_name = build_plot(nodes, edges)
        chart_event = st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displaylogo": False},
            on_select="rerun",
            selection_mode=["points"],
            key="kg_plot",
        )
        clicked_name = ""
        if isinstance(chart_event, dict):
            points = (chart_event.get("selection") or {}).get("points") or []
            if points:
                custom = points[0].get("customdata")
                if isinstance(custom, str):
                    clicked_name = custom
                elif isinstance(custom, list) and custom:
                    clicked_name = str(custom[0])
        elif hasattr(chart_event, "selection") and getattr(chart_event.selection, "points", None):
            first = chart_event.selection.points[0]
            custom = first.get("customdata")
            if isinstance(custom, str):
                clicked_name = custom
            elif isinstance(custom, list) and custom:
                clicked_name = str(custom[0])

        if clicked_name:
            st.session_state["kg_selected_node"] = clicked_name
            st.success(f"已选中节点：{clicked_name}")
        st.info("可点击图谱节点或通过右侧检索定位节点详情。")

    with col_detail:
        st.subheader("实体检索")
        keyword = st.text_input("输入实体关键词", placeholder="例如：稻瘟病")
        if keyword:
            results = search_graph_nodes(keyword, limit=30)
            if results:
                options = [r.get("name", "") for r in results]
                selected = st.selectbox("检索结果", options=options, key="kg_search_select")
                if st.button("查看该节点", use_container_width=True):
                    st.session_state["kg_selected_node"] = selected
            else:
                st.info("未检索到匹配实体。")

        selected_node = st.session_state.get("kg_selected_node", "")
        if selected_node:
            render_node_detail(selected_node)
        else:
            st.info("请先在右侧检索实体后查看详情。")


if __name__ == "__main__":
    main()
