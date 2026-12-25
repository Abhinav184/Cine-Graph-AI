"""Hybrid GraphRAG orchestrator combining Neo4j graph traversal, vector search, and Ollama."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

from src.graph_formatter import build_grounded_context
from src.neo4j_client import Neo4jClient, Subgraph
from src.ollama_client import OllamaClient, QueryPlan

logger = logging.getLogger(__name__)

_ANSWER_SYSTEM_PROMPT = """\
You are Cine-Graph AI, a precise, analytical cinema intelligence engine backed by a deterministic IMDb + TMDB Knowledge Graph.

Strict Grounding Rules:
1. Answer ONLY using facts present in the RETRIEVED KNOWLEDGE GRAPH CONTEXT below.
2. Never invent movies, release years, ratings, cast members, or sequels that are not in the retrieved context.
3. Highlight key relationships clearly: directors, frequent collaborators (with film counts), composers, IMDb ratings, and franchise/sequel chains.
4. For shortest-path queries, trace the exact step-by-step chain connecting the two entities.
5. Keep your tone crisp, authoritative, and concise—like a scientific telemetry briefing. Use bullet points or short paragraphs for readability.
6. If the retrieved context does not cover part of the user's question, state clearly what is missing from the current dataset slice.
"""


@dataclass
class QueryResult:
    """Output bundle containing the structured plan, exact subgraph, and streaming LLM answer."""

    plan: QueryPlan
    subgraph: Subgraph
    context_text: str
    answer_stream: Iterator[str]
    warnings: list[str] = field(default_factory=list)


class CineGraphRAG:
    """Core Hybrid GraphRAG service decoupled from UI frameworks."""

    def __init__(self, neo4j_client: Neo4jClient, ollama_client: OllamaClient) -> None:
        self.neo4j = neo4j_client
        self.ollama = ollama_client

    def run_query(
        self,
        question: str,
        force_shortest_path: bool = False,
        path_entities: tuple[str, str] | None = None,
    ) -> QueryResult:
        """Execute Hybrid GraphRAG: Plan -> Graph + Vector Retrieval -> Grounded Streaming."""
        warnings: list[str] = []

        if force_shortest_path and path_entities and all(e.strip() for e in path_entities):
            plan = QueryPlan(
                intent="shortest_path",
                entities=[path_entities[0].strip(), path_entities[1].strip()],
                semantic_query=question,
            )
        else:
            plan = self.ollama.extract_query_plan(question)

        logger.info(
            "QueryPlan | intent=%s | entities=%s | genre=%s | years=%s-%s",
            plan.intent,
            plan.entities,
            plan.genre,
            plan.min_year,
            plan.max_year,
        )

        combined = Subgraph()

        # 1) Shortest Path Mode ("Six Degrees")
        if plan.intent == "shortest_path" and len(plan.entities) >= 2:
            path_subgraph = self.neo4j.fetch_shortest_path(
                entity_a=plan.entities[0],
                entity_b=plan.entities[1],
            )
            combined.merge(path_subgraph)
            if combined.is_empty:
                warnings.append(
                    f"No connection path found within 6 hops between '{plan.entities[0]}' "
                    f"and '{plan.entities[1]}' in the ingested dataset."
                )

        # 2) Deterministic Entity Graph Traversal
        elif plan.intent == "entity_explore" and plan.entities:
            entity_subgraph = self.neo4j.fetch_entity_subgraph(
                entities=plan.entities,
                genre=plan.genre,
                min_year=plan.min_year,
                max_year=plan.max_year,
            )
            combined.merge(entity_subgraph)

            if len(combined.nodes) < 12:
                try:
                    query_vec = self.ollama.embed(plan.semantic_query or question)
                    vec_subgraph = self.neo4j.fetch_semantic_subgraph(
                        embedding=query_vec,
                        top_k=5,
                        genre=plan.genre,
                        min_year=plan.min_year,
                        max_year=plan.max_year,
                    )
                    combined.merge(vec_subgraph)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Semantic augmentation skipped: %s", exc)

        # 3) Semantic Plot Vector Search (default or fallback when entity match is empty)
        if combined.is_empty and plan.intent != "shortest_path":
            if plan.entities:
                warnings.append(
                    f"No exact graph match for {', '.join(plan.entities)}; "
                    "switched to semantic plot vector search."
                )
            query_vec = self.ollama.embed(plan.semantic_query or question)
            vec_subgraph = self.neo4j.fetch_semantic_subgraph(
                embedding=query_vec,
                top_k=8,
                genre=plan.genre,
                min_year=plan.min_year,
                max_year=plan.max_year,
            )
            combined.merge(vec_subgraph)

        context_text = build_grounded_context(combined)
        messages = [
            {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"USER QUESTION:\n{question}\n\n"
                    f"RETRIEVED KNOWLEDGE GRAPH CONTEXT:\n{context_text}\n\n"
                    "Provide a clear, grounded answer based strictly on the retrieved context."
                ),
            },
        ]

        answer_stream = self.ollama.stream_chat(messages=messages, temperature=0.2)
        return QueryResult(
            plan=plan,
            subgraph=combined,
            context_text=context_text,
            answer_stream=answer_stream,
            warnings=warnings,
        )

    def expand_node(self, node_id: str, limit: int = 20) -> Subgraph:
        """Dynamically fetch 1-hop connections for Rabbit Hole exploration."""
        return self.neo4j.expand_node(node_id=node_id, limit=limit)
