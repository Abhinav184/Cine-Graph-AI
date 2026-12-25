"""Cine-Graph AI — Split-Screen Hybrid GraphRAG Movie Intelligence HUD."""

from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Any

import streamlit as st
from pydantic import ValidationError
from st_link_analysis import st_link_analysis

from src.config import Settings, get_settings, setup_logging
from src.graph_formatter import (
    GraphFilters,
    get_edge_styles,
    get_node_styles,
    to_link_analysis_elements,
)
from src.graphrag import CineGraphRAG
from src.neo4j_client import GraphNode, Neo4jClient, Neo4jUnavailableError, Subgraph
from src.ollama_client import OllamaClient, OllamaModelError, OllamaUnavailableError

logger = logging.getLogger("cine_graph.ui")

st.set_page_config(
    page_title="CINE-GRAPH AI // Movie Knowledge Telemetry",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"

PRESET_PROMPTS = [
    "Tell me about Christopher Nolan's sci-fi movies and his frequent collaborators.",
    "Which movies belong to The Dark Knight collection and how are they linked?",
    "Recommend cerebral movies about dreams, memory, or time manipulation.",
    "How are Christopher Nolan and Bong Joon-ho connected?",
]


def load_styles() -> None:
    """Inject Nolan / Sci-Fi HUD stylesheet cleanly via st.html."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.html(f"<style>{css}</style>")


@st.cache_resource(show_spinner=False)
def init_services(
    neo4j_uri: str,
    neo4j_username: str,
    neo4j_password: str,
    neo4j_database: str,
    ollama_base_url: str,
    ollama_chat_model: str,
    ollama_embed_model: str,
    ollama_num_ctx: int,
) -> tuple[Neo4jClient, OllamaClient, CineGraphRAG]:
    """Initialize and cache Neo4j, Ollama, and GraphRAG clients."""
    neo4j_client = Neo4jClient(
        uri=neo4j_uri,
        username=neo4j_username,
        password=neo4j_password,
        database=neo4j_database,
    )
    ollama_client = OllamaClient(
        base_url=ollama_base_url,
        chat_model=ollama_chat_model,
        embed_model=ollama_embed_model,
        num_ctx=ollama_num_ctx,
    )
    rag = CineGraphRAG(neo4j_client=neo4j_client, ollama_client=ollama_client)
    return neo4j_client, ollama_client, rag


def init_session_state() -> None:
    """Ensure session keys exist before rendering."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("subgraph", Subgraph())
    st.session_state.setdefault("last_action_sig", None)
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("last_warnings", [])


def render_hud_status_bar(
    ollama_ok: bool,
    neo4j_ok: bool,
    settings: Settings,
) -> None:
    """Render top scientific telemetry banner."""
    system_online = ollama_ok and neo4j_ok
    dot_class = "hud-dot-online" if system_online else "hud-dot-offline"
    status_text = "ONLINE" if system_online else "DEGRADED"
    engine_label = f"OLLAMA LOCAL ({html.escape(settings.ollama_chat_model)})"
    db_label = "NEO4J AURA" if neo4j_ok else "NEO4J OFFLINE"

    st.html(
        f"""
        <div class="hud-status-bar">
          <span><span class="{dot_class}">●</span> SYSTEM: {status_text} // CINE-GRAPH AI v1.0</span>
          <span>ENGINE: {engine_label} &nbsp;|&nbsp; CTX: {settings.ollama_num_ctx} &nbsp;|&nbsp; DB: {db_label}</span>
        </div>
        """
    )


def render_node_dossier(subgraph: Subgraph, rag: CineGraphRAG) -> None:
    """Render quick node metadata inspector and manual Rabbit Hole expander."""
    if subgraph.is_empty:
        return

    nodes = list(subgraph.nodes.values())
    nodes.sort(key=lambda n: (n.label != "Movie", str(n.properties.get("title") or n.properties.get("name") or "")))
    labels = [
        f"[{n.label}] {n.properties.get('title') or n.properties.get('name') or n.id}"
        for n in nodes
    ]

    col_sel, col_btn = st.columns([3, 1.2], vertical_alignment="bottom")
    with col_sel:
        selected_idx = st.selectbox(
            "NODE DOSSIER INSPECTOR",
            options=range(len(nodes)),
            format_func=lambda i: labels[i],
            key="dossier_node_select",
        )
    selected: GraphNode = nodes[selected_idx]

    with col_btn:
        if st.button("EXPAND 1-HOP", key="manual_expand_btn", use_container_width=True):
            try:
                expanded = rag.expand_node(selected.id, limit=20)
                st.session_state.subgraph.merge(expanded)
                st.rerun()
            except Neo4jUnavailableError as exc:
                st.html(f'<div class="hud-error">{html.escape(str(exc))}</div>')

    props = selected.properties
    title = html.escape(str(props.get("title") or props.get("name") or selected.id))
    meta_parts = [f"TYPE: {selected.label.upper()}", f"ID: {selected.id}"]
    if props.get("year"):
        meta_parts.append(f"YEAR: {props['year']}")
    if props.get("rating"):
        meta_parts.append(f"IMDB: ★ {props['rating']}")
    if props.get("role"):
        meta_parts.append(f"ROLE: {props['role']}")
    if props.get("genres"):
        genres_str = (
            ", ".join(props["genres"])
            if isinstance(props["genres"], list)
            else str(props["genres"])
        )
        meta_parts.append(f"GENRES: {genres_str}")

    overview = html.escape(str(props.get("overview") or "").strip())
    image_url = props.get("poster_url") or props.get("profile_url")

    card_col1, card_col2 = st.columns([1, 3.5]) if image_url else (None, st.container())
    if image_url and card_col1 is not None:
        with card_col1:
            st.image(image_url, use_container_width=True)
    with card_col2:
        st.html(
            f"""
            <div class="hud-dossier">
              <div class="hud-dossier-title">{title}</div>
              <div class="hud-dossier-meta">{html.escape(' // '.join(meta_parts))}</div>
              <div style="font-size: 0.85rem; color: #CBD5E1; line-height: 1.5;">
                {overview if overview else 'Select any node on the canvas or click EXPAND 1-HOP to explore deeper links.'}
              </div>
            </div>
            """
        )


def handle_graph_action(event_payload: Any, rag: CineGraphRAG) -> None:
    """Process double-click / toolbar expand & remove actions from st-link-analysis."""
    if not isinstance(event_payload, dict):
        return

    action = event_payload.get("action")
    data = event_payload.get("data") or {}
    node_ids = data.get("node_ids") or event_payload.get("node_ids") or []
    if not action or not node_ids:
        return

    sig = (action, tuple(node_ids), event_payload.get("timestamp"))
    if st.session_state.last_action_sig == sig:
        return
    st.session_state.last_action_sig = sig

    if action == "expand":
        for nid in node_ids[:3]:
            try:
                expanded = rag.expand_node(str(nid), limit=20)
                st.session_state.subgraph.merge(expanded)
            except Neo4jUnavailableError as exc:
                st.session_state.last_warnings = [str(exc)]
        st.rerun()
    elif action == "remove":
        sub: Subgraph = st.session_state.subgraph
        remove_set = {str(nid) for nid in node_ids}
        for nid in remove_set:
            sub.nodes.pop(nid, None)
        sub.edges = {
            eid: edge
            for eid, edge in sub.edges.items()
            if edge.source not in remove_set and edge.target not in remove_set
        }
        st.rerun()


def main() -> None:
    load_styles()
    init_session_state()

    try:
        settings = get_settings()
    except ValidationError as exc:
        st.html(
            f"""
            <div class="hud-error">
              <strong>CONFIGURATION ERROR // MISSING ENVIRONMENT VARIABLES</strong><br/>
              Copy <code>.env.example</code> to <code>.env</code> and provide your Neo4j AuraDB credentials.<br/>
              <pre style="margin-top:8px;font-size:0.72rem;">{html.escape(str(exc))}</pre>
            </div>
            """
        )
        st.stop()

    setup_logging(settings.log_level)

    neo4j_client, ollama_client, rag = init_services(
        neo4j_uri=settings.neo4j_uri,
        neo4j_username=settings.neo4j_username,
        neo4j_password=settings.neo4j_password,
        neo4j_database=settings.neo4j_database,
        ollama_base_url=settings.ollama_base_url,
        ollama_chat_model=settings.ollama_chat_model,
        ollama_embed_model=settings.ollama_embed_model,
        ollama_num_ctx=settings.ollama_num_ctx,
    )

    ollama_ok, ollama_msg = ollama_client.health_check()
    neo4j_ok, neo4j_msg = neo4j_client.health_check()

    render_hud_status_bar(ollama_ok=ollama_ok, neo4j_ok=neo4j_ok, settings=settings)

    if not ollama_ok:
        st.html(f'<div class="hud-error">OLLAMA OFFLINE // {html.escape(ollama_msg)}</div>')
    if not neo4j_ok:
        st.html(f'<div class="hud-error">NEO4J AURA OFFLINE // {html.escape(neo4j_msg)}</div>')

    with st.sidebar:
        st.markdown("## QUERY MODE")
        six_degrees_mode = st.toggle(
            "Six Degrees (Shortest Path)",
            value=False,
            help="Find the shortest Neo4j path connecting two people or movies.",
        )

        entity_a = ""
        entity_b = ""
        run_path_clicked = False
        if six_degrees_mode:
            entity_a = st.text_input("Entity A", placeholder="Christopher Nolan")
            entity_b = st.text_input("Entity B", placeholder="Bong Joon-ho")
            run_path_clicked = st.button("TRACE SHORTEST PATH", use_container_width=True)

        st.markdown("---")
        st.markdown("## GRAPH FILTERS")
        show_cast = st.checkbox("Show Cast (ACTED_IN)", value=True)
        show_crew = st.checkbox("Show Crew (DIRECTED / COMPOSED_BY)", value=True)
        show_franchises = st.checkbox("Show Sequels & Collections", value=True)
        min_rating = st.slider("Min IMDb Rating", min_value=0.0, max_value=9.5, value=0.0, step=0.5)
        layout_name = st.selectbox(
            "Orbital Layout",
            options=["cose", "concentric", "breadthfirst", "grid"],
            index=0,
        )

        st.markdown("---")
        st.markdown("## QUICK QUERIES")
        for idx, preset in enumerate(PRESET_PROMPTS):
            if st.button(preset, key=f"preset_{idx}", use_container_width=True):
                st.session_state.pending_prompt = preset

        st.markdown("---")
        st.markdown("## TELEMETRY STATS")
        if neo4j_ok:
            stats = neo4j_client.get_graph_stats()
            st.caption(
                f"MOVIES: {stats['movies']:,} | PEOPLE: {stats['people']:,}\n\n"
                f"COLLECTIONS: {stats['collections']:,} | EDGES: {stats['relationships']:,}"
            )
            if stats["movies"] == 0:
                st.warning("Database is empty. Run `python scripts/ingest.py` first.")

        if st.button("RESET SESSION", use_container_width=True):
            st.session_state.messages = []
            st.session_state.subgraph = Subgraph()
            st.session_state.last_warnings = []
            st.rerun()

    filters = GraphFilters(
        show_cast=show_cast,
        show_crew=show_crew,
        show_franchises=show_franchises,
        min_rating=min_rating,
    )

    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    typed_prompt = st.chat_input(
        "Ask about directors, actors, collaborators, sequels, or plot themes...",
        disabled=not (ollama_ok and neo4j_ok),
    )

    active_prompt: str | None = None
    force_shortest_path = False
    path_entities: tuple[str, str] | None = None

    if run_path_clicked and entity_a.strip() and entity_b.strip():
        active_prompt = f"How are {entity_a.strip()} and {entity_b.strip()} connected?"
        force_shortest_path = True
        path_entities = (entity_a.strip(), entity_b.strip())
    elif typed_prompt:
        active_prompt = typed_prompt
    elif st.session_state.pending_prompt:
        active_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    with left_col:
        st.html(
            '<div class="hud-pane-header">'
            '<span>// INTELLIGENCE BRIEFING</span>'
            '<span class="hud-badge">HYBRID GRAPHRAG</span>'
            '</div>'
        )

        if not st.session_state.messages and not active_prompt:
            st.html(
                """
                <div class="hud-dossier">
                  <div class="hud-dossier-title">AWAITING QUERY VECTOR</div>
                  <div style="font-size: 0.88rem; color: #CBD5E1; line-height: 1.55;">
                    Query any director, actor, composer, film, or plot theme. Cine-Graph AI retrieves
                    the deterministic subgraph from <strong>Neo4j AuraDB</strong>, renders it on the
                    right telemetry canvas, and streams a grounded briefing via local <strong>Ollama</strong>.
                  </div>
                </div>
                """
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if active_prompt:
            st.session_state.messages.append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Traversing Neo4j knowledge graph & vector index..."):
                        result = rag.run_query(
                            question=active_prompt,
                            force_shortest_path=force_shortest_path,
                            path_entities=path_entities,
                        )
                    st.session_state.subgraph = result.subgraph
                    st.session_state.last_warnings = result.warnings

                    for warn in result.warnings:
                        st.html(f'<div class="hud-alert">{html.escape(warn)}</div>')

                    full_answer = st.write_stream(result.answer_stream)
                    st.session_state.messages.append({"role": "assistant", "content": full_answer})
                except (OllamaUnavailableError, OllamaModelError, Neo4jUnavailableError) as exc:
                    err_html = f'<div class="hud-error">PIPELINE FAULT // {html.escape(str(exc))}</div>'
                    st.html(err_html)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"Error: {exc}"}
                    )

    with right_col:
        sub: Subgraph = st.session_state.subgraph
        elements = to_link_analysis_elements(sub, filters=filters)
        node_count = len(elements["nodes"])
        edge_count = len(elements["edges"])

        st.html(
            f"""
            <div class="hud-pane-header">
              <span>// KNOWLEDGE GRAPH TELEMETRY</span>
              <span class="hud-badge">NODES: {node_count} | EDGES: {edge_count}</span>
            </div>
            <div class="hud-legend">
              <span class="hud-legend-item"><span class="hud-swatch" style="background:#0EA5E9;"></span>Movie</span>
              <span class="hud-legend-item"><span class="hud-swatch" style="background:#F59E0B;"></span>Director</span>
              <span class="hud-legend-item"><span class="hud-swatch" style="background:#94A3B8;"></span>Actor</span>
              <span class="hud-legend-item"><span class="hud-swatch" style="background:#A78BFA;"></span>Composer</span>
              <span class="hud-legend-item"><span class="hud-swatch" style="background:#2DD4BF;"></span>Collection</span>
            </div>
            """
        )

        if node_count == 0:
            st.html(
                """
                <div class="hud-dossier" style="min-height: 420px; display: flex; align-items: center; justify-content: center; text-align: center;">
                  <div>
                    <div class="hud-dossier-title">GRAPH CANVAS STANDBY</div>
                    <div class="hud-dossier-meta">Submit a query on the left or choose a preset from the sidebar.</div>
                    <div class="hud-dossier-meta">Double-click any rendered node to expand 1-hop connections.</div>
                  </div>
                </div>
                """
            )
        else:
            event_payload = st_link_analysis(
                elements=elements,
                layout=layout_name,
                node_styles=get_node_styles(),
                edge_styles=get_edge_styles(),
                node_actions=["expand", "remove"],
                height=520,
                key="cine_graph_canvas",
            )
            handle_graph_action(event_payload, rag=rag)
            render_node_dossier(sub, rag=rag)


if __name__ == "__main__":
    main()
