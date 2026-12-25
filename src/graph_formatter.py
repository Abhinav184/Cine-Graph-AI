"""Formatting utilities converting Neo4j Subgraphs into st-link-analysis payloads and LLM context."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from st_link_analysis import EdgeStyle, NodeStyle

from src.neo4j_client import GraphNode, Subgraph

try:
    from st_link_analysis.component.icons import SUPPORTED_ICONS
except ImportError:
    SUPPORTED_ICONS = set()


@dataclass(slots=True)
class GraphFilters:
    """User-selected UI filters for graph visualization."""

    show_cast: bool = True
    show_crew: bool = True
    show_franchises: bool = True
    min_rating: float = 0.0


def _safe_icon(preferred: str, fallback: str | None = None) -> str | None:
    if not SUPPORTED_ICONS:
        return preferred
    if preferred in SUPPORTED_ICONS:
        return preferred
    if fallback and fallback in SUPPORTED_ICONS:
        return fallback
    return None


def get_node_styles() -> list[NodeStyle]:
    """Return Nolan / Sci-Fi HUD Cytoscape node styles."""
    return [
        NodeStyle(
            "Movie",
            color="#0EA5E9",
            caption="title",
            icon=_safe_icon("movie", "description"),
        ),
        NodeStyle(
            "Director",
            color="#F59E0B",
            caption="name",
            icon=_safe_icon("videocam", "person"),
        ),
        NodeStyle(
            "Actor",
            color="#94A3B8",
            caption="name",
            icon=_safe_icon("person"),
        ),
        NodeStyle(
            "Composer",
            color="#A78BFA",
            caption="name",
            icon=_safe_icon("music_note", "person"),
        ),
        NodeStyle(
            "Person",
            color="#64748B",
            caption="name",
            icon=_safe_icon("person"),
        ),
        NodeStyle(
            "Collection",
            color="#2DD4BF",
            caption="name",
            icon=_safe_icon("hub", "folder"),
        ),
    ]


def get_edge_styles() -> list[EdgeStyle]:
    """Return Nolan / Sci-Fi HUD Cytoscape edge styles."""
    return [
        EdgeStyle("DIRECTED", color="#F59E0B", caption="label", directed=True),
        EdgeStyle("ACTED_IN", color="#64748B", caption=None, directed=True),
        EdgeStyle("COMPOSED_BY", color="#A78BFA", caption="label", directed=True),
        EdgeStyle("SEQUEL_OF", color="#38BDF8", caption="label", directed=True),
        EdgeStyle("PART_OF_COLLECTION", color="#2DD4BF", caption="label", directed=False),
    ]


def to_link_analysis_elements(
    subgraph: Subgraph,
    filters: GraphFilters | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Convert a Subgraph into st-link-analysis Cytoscape JSON with active UI filters."""
    active_filters = filters or GraphFilters()

    allowed_edge_types: set[str] = set()
    if active_filters.show_cast:
        allowed_edge_types.add("ACTED_IN")
    if active_filters.show_crew:
        allowed_edge_types.update({"DIRECTED", "COMPOSED_BY"})
    if active_filters.show_franchises:
        allowed_edge_types.update({"SEQUEL_OF", "PART_OF_COLLECTION"})

    kept_node_ids: set[str] = set()
    for node_id, node in subgraph.nodes.items():
        if node.label == "Movie":
            rating = float(node.properties.get("rating") or 0.0)
            if rating < active_filters.min_rating:
                continue
        kept_node_ids.add(node_id)

    filtered_edges: list[dict[str, Any]] = []
    connected_ids: set[str] = set()
    for edge in subgraph.edges.values():
        if edge.label not in allowed_edge_types:
            continue
        if edge.source not in kept_node_ids or edge.target not in kept_node_ids:
            continue
        edge_data: dict[str, Any] = {
            "id": edge.id,
            "label": edge.label,
            "source": edge.source,
            "target": edge.target,
        }
        if edge.properties.get("characters"):
            edge_data["characters"] = edge.properties["characters"]
        filtered_edges.append({"data": edge_data})
        connected_ids.add(edge.source)
        connected_ids.add(edge.target)

    filtered_nodes: list[dict[str, Any]] = []
    for node_id in kept_node_ids:
        if filtered_edges and node_id not in connected_ids:
            continue
        node = subgraph.nodes[node_id]
        filtered_nodes.append({"data": _serialize_node_data(node)})

    return {"nodes": filtered_nodes, "edges": filtered_edges}


def _serialize_node_data(node: GraphNode) -> dict[str, Any]:
    """Prepare clean JSON-serializable node properties for Cytoscape inspector."""
    data: dict[str, Any] = {
        "id": node.id,
        "label": node.label,
    }
    for key, value in node.properties.items():
        if key in ("id", "label", "embedding") or value is None:
            continue
        if isinstance(value, list):
            data[key] = ", ".join(str(v) for v in value)
        else:
            data[key] = value

    if node.label == "Movie":
        data.setdefault("title", node.id)
    else:
        data.setdefault("name", node.id)
    return data


def build_grounded_context(subgraph: Subgraph, max_chars: int = 6500) -> str:
    """Summarize deterministic Neo4j facts into a compact prompt context for Ollama."""
    if subgraph.is_empty:
        return "NO MATCHING GRAPH RECORDS FOUND."

    lines: list[str] = []

    if subgraph.shortest_path_summary:
        lines.append("=== SHORTEST CONNECTION PATH ===")
        for idx, hop in enumerate(subgraph.shortest_path_summary, start=1):
            lines.append(f"{idx}. {hop}")
        lines.append("")

    movies = [n for n in subgraph.nodes.values() if n.label == "Movie"]
    movies.sort(key=lambda n: float(n.properties.get("rating") or 0.0), reverse=True)

    if movies:
        lines.append("=== MOVIES IN RETRIEVED SUBGRAPH ===")
        for m in movies[:22]:
            p = m.properties
            genres = ", ".join(p.get("genres") or []) if isinstance(p.get("genres"), list) else str(p.get("genres") or "")
            overview = str(p.get("overview") or "").strip()
            if len(overview) > 220:
                overview = overview[:217] + "..."
            lines.append(
                f"- {p.get('title')} ({p.get('year', 'N/A')}) | IMDb: {p.get('rating', 'N/A')} "
                f"| Votes: {p.get('votes', 'N/A')} | Genres: {genres}"
                + (f" | Plot: {overview}" if overview else "")
            )
        lines.append("")

    directed_by: dict[str, list[str]] = {}
    acted_in: dict[str, list[str]] = {}
    composed_by: dict[str, list[str]] = {}
    franchises: list[str] = []

    for edge in subgraph.edges.values():
        src = subgraph.nodes.get(edge.source)
        dst = subgraph.nodes.get(edge.target)
        if not src or not dst:
            continue
        src_name = str(src.properties.get("name") or src.properties.get("title") or src.id)
        dst_name = str(dst.properties.get("title") or dst.properties.get("name") or dst.id)

        if edge.label == "DIRECTED":
            directed_by.setdefault(src_name, []).append(dst_name)
        elif edge.label == "ACTED_IN":
            role = edge.properties.get("characters")
            movie_label = f"{dst_name} (as {role})" if role else dst_name
            acted_in.setdefault(src_name, []).append(movie_label)
        elif edge.label == "COMPOSED_BY":
            composed_by.setdefault(src_name, []).append(dst_name)
        elif edge.label == "SEQUEL_OF":
            franchises.append(f"{src_name} is a sequel to {dst_name}")
        elif edge.label == "PART_OF_COLLECTION":
            franchises.append(f"{src_name} belongs to collection '{dst_name}'")

    if directed_by:
        lines.append("=== DIRECTORS ===")
        for person, titles in sorted(directed_by.items(), key=lambda x: len(x[1]), reverse=True)[:10]:
            lines.append(f"- {person}: {', '.join(sorted(set(titles)))}")
        lines.append("")

    if composed_by:
        lines.append("=== COMPOSERS ===")
        for person, titles in sorted(composed_by.items(), key=lambda x: len(x[1]), reverse=True)[:8]:
            lines.append(f"- {person}: {', '.join(sorted(set(titles)))}")
        lines.append("")

    if acted_in:
        lines.append("=== KEY CAST & FREQUENT COLLABORATORS ===")
        ranked_actors = sorted(acted_in.items(), key=lambda x: len(x[1]), reverse=True)[:18]
        for person, credits in ranked_actors:
            lines.append(f"- {person} ({len(credits)} film(s)): {', '.join(credits[:6])}")
        lines.append("")

    collab_counter: Counter[tuple[str, str]] = Counter()
    movie_people: dict[str, list[str]] = {}
    for edge in subgraph.edges.values():
        if edge.label in ("DIRECTED", "ACTED_IN", "COMPOSED_BY"):
            person_node = subgraph.nodes.get(edge.source)
            if person_node:
                pname = str(person_node.properties.get("name") or person_node.id)
                movie_people.setdefault(edge.target, []).append(pname)
    for people_list in movie_people.values():
        unique_people = sorted(set(people_list))
        for i, a in enumerate(unique_people):
            for b in unique_people[i + 1 :]:
                collab_counter[(a, b)] += 1

    recurring = [(pair, cnt) for pair, cnt in collab_counter.most_common(10) if cnt >= 2]
    if recurring:
        lines.append("=== FREQUENT COLLABORATION PAIRS (2+ SHARED FILMS) ===")
        for (a, b), count in recurring:
            lines.append(f"- {a} & {b}: {count} shared films in subgraph")
        lines.append("")

    if franchises:
        lines.append("=== SEQUELS & FRANCHISE COLLECTIONS ===")
        for item in sorted(set(franchises))[:15]:
            lines.append(f"- {item}")
        lines.append("")

    full_text = "\n".join(lines).strip()
    if len(full_text) > max_chars:
        return full_text[:max_chars] + "\n...[context truncated to preserve 4096-token budget]"
    return full_text
