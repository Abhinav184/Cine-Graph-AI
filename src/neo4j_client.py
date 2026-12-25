"""Parameterized Neo4j AuraDB Free client for graph retrieval and vector search."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable
from neo4j.graph import Node, Path, Relationship

logger = logging.getLogger(__name__)


class Neo4jUnavailableError(RuntimeError):
    """Raised when Neo4j AuraDB cannot be reached (e.g., paused free tier)."""


@dataclass(slots=True)
class GraphNode:
    """Normalized graph node ready for formatting and LLM context."""

    id: str
    label: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphEdge:
    """Normalized directed/undirected relationship."""

    id: str
    source: str
    target: str
    label: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class Subgraph:
    """Deterministic collection of deduplicated nodes and edges."""

    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: dict[str, GraphEdge] = field(default_factory=dict)
    semantic_hits: list[dict[str, Any]] = field(default_factory=list)
    shortest_path_summary: list[str] = field(default_factory=list)

    def add_node(self, node: GraphNode) -> None:
        if node.id not in self.nodes:
            self.nodes[node.id] = node
        else:
            existing = self.nodes[node.id]
            if _label_priority(node.label) > _label_priority(existing.label):
                existing.label = node.label
            existing.properties.update(
                {k: v for k, v in node.properties.items() if v is not None}
            )

    def add_edge(self, edge: GraphEdge) -> None:
        if edge.id not in self.edges:
            self.edges[edge.id] = edge

    def merge(self, other: Subgraph) -> None:
        for node in other.nodes.values():
            self.add_node(node)
        for edge in other.edges.values():
            self.add_edge(edge)
        if other.semantic_hits:
            seen_ids = {h.get("tconst") for h in self.semantic_hits}
            for hit in other.semantic_hits:
                if hit.get("tconst") not in seen_ids:
                    self.semantic_hits.append(hit)
                    seen_ids.add(hit.get("tconst"))
        if other.shortest_path_summary:
            self.shortest_path_summary.extend(other.shortest_path_summary)

    @property
    def is_empty(self) -> bool:
        return len(self.nodes) == 0


def _label_priority(label: str) -> int:
    return {
        "Collection": 5,
        "Movie": 4,
        "Director": 3,
        "Composer": 2,
        "Actor": 1,
        "Person": 0,
    }.get(label, 0)


def _primary_label(labels: frozenset[str] | set[str]) -> str:
    for candidate in ("Collection", "Movie", "Director", "Composer", "Actor", "Person"):
        if candidate in labels:
            return candidate
    return next(iter(labels), "Entity")


def _node_business_id(node: Node) -> str:
    props = dict(node)
    if "tconst" in props:
        return str(props["tconst"])
    if "nconst" in props:
        return str(props["nconst"])
    if "id" in props and "Collection" in node.labels:
        return f"col:{props['id']}"
    return str(node.element_id)


def _to_graph_node(node: Node) -> GraphNode:
    props = {k: v for k, v in dict(node).items() if k != "embedding"}
    label = _primary_label(set(node.labels))
    node_id = _node_business_id(node)
    props.setdefault("id", node_id)
    props.setdefault("label", label)
    if label == "Movie" and "title" not in props:
        props["title"] = node_id
    if label != "Movie" and "name" not in props:
        props["name"] = props.get("title", node_id)
    return GraphNode(id=node_id, label=label, properties=props)


def _to_graph_edge(rel: Relationship, start_id: str, end_id: str) -> GraphEdge:
    rel_type = rel.type
    edge_id = f"{start_id}__{rel_type}__{end_id}"
    props = dict(rel)
    props["label"] = rel_type
    return GraphEdge(
        id=edge_id,
        source=start_id,
        target=end_id,
        label=rel_type,
        properties=props,
    )


class Neo4jClient:
    """Thread-safe wrapper around the Neo4j Bolt driver."""

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
    ) -> None:
        self.uri = uri
        self.database = database
        self._driver: Driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            max_connection_lifetime=1800,
        )

    def close(self) -> None:
        self._driver.close()

    def health_check(self) -> tuple[bool, str]:
        """Check connectivity to Neo4j AuraDB."""
        try:
            self._driver.verify_connectivity()
            return True, "Neo4j AuraDB connected"
        except AuthError:
            return False, "Neo4j authentication failed. Verify NEO4J_USERNAME and NEO4J_PASSWORD."
        except (ServiceUnavailable, Neo4jError) as exc:
            logger.warning("Neo4j health check failed: %s", exc)
            return (
                False,
                "Cannot connect to Neo4j AuraDB. Free instances auto-pause after 3 days of "
                "inactivity—resume it at console.neo4j.io.",
            )

    def init_schema(self, embedding_dimensions: int = 768) -> None:
        """Create idempotent constraints, lookup indexes, and the plot vector index."""
        statements = [
            "CREATE CONSTRAINT movie_tconst_unique IF NOT EXISTS "
            "FOR (m:Movie) REQUIRE m.tconst IS UNIQUE",
            "CREATE CONSTRAINT person_nconst_unique IF NOT EXISTS "
            "FOR (p:Person) REQUIRE p.nconst IS UNIQUE",
            "CREATE CONSTRAINT collection_id_unique IF NOT EXISTS "
            "FOR (c:Collection) REQUIRE c.id IS UNIQUE",
            "CREATE INDEX movie_title_idx IF NOT EXISTS FOR (m:Movie) ON (m.title)",
            "CREATE INDEX person_name_idx IF NOT EXISTS FOR (p:Person) ON (p.name)",
            "CREATE INDEX movie_rating_idx IF NOT EXISTS FOR (m:Movie) ON (m.rating)",
            (
                "CREATE VECTOR INDEX movie_plot_embedding IF NOT EXISTS "
                "FOR (m:Movie) ON (m.embedding) "
                "OPTIONS { indexConfig: { "
                f"`vector.dimensions`: {int(embedding_dimensions)}, "
                "`vector.similarity_function`: 'cosine' "
                "} }"
            ),
        ]
        with self._driver.session(database=self.database) as session:
            for cypher in statements:
                session.run(cypher)
        logger.info("Neo4j constraints, indexes, and vector index ensured.")

    def get_graph_stats(self) -> dict[str, int]:
        """Return high-level counts for the HUD sidebar."""
        cypher = """
        MATCH (m:Movie) WITH count(m) AS movies
        MATCH (p:Person) WITH movies, count(p) AS people
        MATCH (c:Collection) WITH movies, people, count(c) AS collections
        MATCH ()-[r]->() RETURN movies, people, collections, count(r) AS relationships
        """
        try:
            with self._driver.session(database=self.database) as session:
                record = session.run(cypher).single()
                if not record:
                    return {"movies": 0, "people": 0, "collections": 0, "relationships": 0}
                return {
                    "movies": int(record["movies"]),
                    "people": int(record["people"]),
                    "collections": int(record["collections"]),
                    "relationships": int(record["relationships"]),
                }
        except (ServiceUnavailable, Neo4jError) as exc:
            logger.warning("Failed to fetch graph stats: %s", exc)
            return {"movies": 0, "people": 0, "collections": 0, "relationships": 0}

    def fetch_entity_subgraph(
        self,
        entities: list[str],
        genre: str | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        limit: int = 55,
    ) -> Subgraph:
        """Retrieve 1-hop and collaborator subgraphs for matched people, movies, or collections."""
        subgraph = Subgraph()
        if not entities:
            return subgraph

        person_cypher = """
        MATCH (p:Person)
        WHERE toLower(p.name) CONTAINS toLower($term)
        WITH p
        ORDER BY CASE WHEN toLower(p.name) = toLower($term) THEN 0 ELSE 1 END, size(p.name) ASC
        LIMIT 2
        MATCH (p)-[r:DIRECTED|ACTED_IN|COMPOSED_BY]->(m:Movie)
        WHERE ($genre IS NULL OR any(g IN coalesce(m.genres, []) WHERE toLower(g) CONTAINS toLower($genre)))
          AND ($min_year IS NULL OR m.year >= $min_year)
          AND ($max_year IS NULL OR m.year <= $max_year)
        WITH p, r, m
        ORDER BY coalesce(m.votes, 0) DESC
        LIMIT $movie_limit
        OPTIONAL MATCH (collab:Person)-[rc:DIRECTED|ACTED_IN|COMPOSED_BY]->(m)
        WHERE collab <> p
        WITH p, r, m, collect({node: collab, rel: rc})[0..4] AS collabs
        OPTIONAL MATCH (m)-[rf:PART_OF_COLLECTION|SEQUEL_OF]-(related)
        RETURN p, r, m, collabs, collect({node: related, rel: rf})[0..4] AS franchise_links
        """

        movie_cypher = """
        MATCH (m:Movie)
        WHERE toLower(m.title) CONTAINS toLower($term)
        WITH m
        ORDER BY CASE WHEN toLower(m.title) = toLower($term) THEN 0 ELSE 1 END, coalesce(m.votes, 0) DESC
        LIMIT 3
        OPTIONAL MATCH (p:Person)-[r:DIRECTED|ACTED_IN|COMPOSED_BY]->(m)
        WITH m, collect({node: p, rel: r})[0..10] AS credits
        OPTIONAL MATCH (m)-[rf:PART_OF_COLLECTION|SEQUEL_OF]-(related)
        RETURN m, credits, collect({node: related, rel: rf})[0..8] AS franchise_links
        """

        collection_cypher = """
        MATCH (c:Collection)
        WHERE toLower(c.name) CONTAINS toLower($term)
        WITH c LIMIT 2
        MATCH (m:Movie)-[r:PART_OF_COLLECTION]->(c)
        OPTIONAL MATCH (m)-[rs:SEQUEL_OF]-(m2:Movie)
        OPTIONAL MATCH (d:Director)-[rd:DIRECTED]->(m)
        RETURN c, m, r, collect({node: m2, rel: rs})[0..4] AS sequels,
               collect({node: d, rel: rd})[0..2] AS directors
        LIMIT $movie_limit
        """

        try:
            with self._driver.session(database=self.database) as session:
                for term in entities[:4]:
                    person_rows = list(
                        session.run(
                            person_cypher,
                            term=term,
                            genre=genre,
                            min_year=min_year,
                            max_year=max_year,
                            movie_limit=min(limit, 18),
                        )
                    )
                    for row in person_rows:
                        p_node = _to_graph_node(row["p"])
                        m_node = _to_graph_node(row["m"])
                        subgraph.add_node(p_node)
                        subgraph.add_node(m_node)
                        subgraph.add_edge(_to_graph_edge(row["r"], p_node.id, m_node.id))

                        for item in row["collabs"]:
                            if item["node"] is None or item["rel"] is None:
                                continue
                            c_node = _to_graph_node(item["node"])
                            subgraph.add_node(c_node)
                            subgraph.add_edge(_to_graph_edge(item["rel"], c_node.id, m_node.id))

                        for item in row["franchise_links"]:
                            if item["node"] is None or item["rel"] is None:
                                continue
                            f_node = _to_graph_node(item["node"])
                            rel = item["rel"]
                            subgraph.add_node(f_node)
                            start_id, end_id = _resolve_rel_endpoints(rel, row["m"], item["node"])
                            subgraph.add_edge(_to_graph_edge(rel, start_id, end_id))

                    movie_rows = list(session.run(movie_cypher, term=term))
                    for row in movie_rows:
                        m_node = _to_graph_node(row["m"])
                        subgraph.add_node(m_node)
                        for item in row["credits"]:
                            if item["node"] is None or item["rel"] is None:
                                continue
                            p_node = _to_graph_node(item["node"])
                            subgraph.add_node(p_node)
                            subgraph.add_edge(_to_graph_edge(item["rel"], p_node.id, m_node.id))
                        for item in row["franchise_links"]:
                            if item["node"] is None or item["rel"] is None:
                                continue
                            f_node = _to_graph_node(item["node"])
                            rel = item["rel"]
                            subgraph.add_node(f_node)
                            start_id, end_id = _resolve_rel_endpoints(rel, row["m"], item["node"])
                            subgraph.add_edge(_to_graph_edge(rel, start_id, end_id))

                    col_rows = list(
                        session.run(collection_cypher, term=term, movie_limit=min(limit, 15))
                    )
                    for row in col_rows:
                        c_node = _to_graph_node(row["c"])
                        m_node = _to_graph_node(row["m"])
                        subgraph.add_node(c_node)
                        subgraph.add_node(m_node)
                        subgraph.add_edge(_to_graph_edge(row["r"], m_node.id, c_node.id))
                        for item in row["sequels"]:
                            if item["node"] is None or item["rel"] is None:
                                continue
                            s_node = _to_graph_node(item["node"])
                            subgraph.add_node(s_node)
                            start_id, end_id = _resolve_rel_endpoints(item["rel"], row["m"], item["node"])
                            subgraph.add_edge(_to_graph_edge(item["rel"], start_id, end_id))
                        for item in row["directors"]:
                            if item["node"] is None or item["rel"] is None:
                                continue
                            d_node = _to_graph_node(item["node"])
                            subgraph.add_node(d_node)
                            subgraph.add_edge(_to_graph_edge(item["rel"], d_node.id, m_node.id))
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jUnavailableError(
                f"Neo4j query failed: {exc}. If using AuraDB Free, confirm the instance is running."
            ) from exc

        return subgraph

    def fetch_semantic_subgraph(
        self,
        embedding: list[float],
        top_k: int = 8,
        genre: str | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
    ) -> Subgraph:
        """Query the movie_plot_embedding vector index and expand 1-hop context."""
        cypher = """
        CALL db.index.vector.queryNodes('movie_plot_embedding', $candidate_k, $embedding)
        YIELD node AS m, score
        WHERE ($genre IS NULL OR any(g IN coalesce(m.genres, []) WHERE toLower(g) CONTAINS toLower($genre)))
          AND ($min_year IS NULL OR m.year >= $min_year)
          AND ($max_year IS NULL OR m.year <= $max_year)
        WITH m, score
        ORDER BY score DESC
        LIMIT $top_k
        OPTIONAL MATCH (p:Person)-[r:DIRECTED|ACTED_IN|COMPOSED_BY]->(m)
        WITH m, score, collect({node: p, rel: r})[0..5] AS credits
        OPTIONAL MATCH (m)-[rf:PART_OF_COLLECTION|SEQUEL_OF]-(related)
        RETURN m, score, credits, collect({node: related, rel: rf})[0..3] AS franchise_links
        """
        subgraph = Subgraph()
        try:
            with self._driver.session(database=self.database) as session:
                rows = list(
                    session.run(
                        cypher,
                        candidate_k=max(top_k * 3, 20),
                        top_k=top_k,
                        embedding=embedding,
                        genre=genre,
                        min_year=min_year,
                        max_year=max_year,
                    )
                )
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jUnavailableError(
                f"Vector search failed: {exc}. Ensure scripts/ingest.py has created "
                "'movie_plot_embedding' and AuraDB is online."
            ) from exc

        for row in rows:
            m_node = _to_graph_node(row["m"])
            score = round(float(row["score"]), 4)
            m_node.properties["semantic_score"] = score
            subgraph.add_node(m_node)
            subgraph.semantic_hits.append(
                {
                    "tconst": m_node.id,
                    "title": m_node.properties.get("title"),
                    "year": m_node.properties.get("year"),
                    "rating": m_node.properties.get("rating"),
                    "score": score,
                    "overview": m_node.properties.get("overview", ""),
                }
            )
            for item in row["credits"]:
                if item["node"] is None or item["rel"] is None:
                    continue
                p_node = _to_graph_node(item["node"])
                subgraph.add_node(p_node)
                subgraph.add_edge(_to_graph_edge(item["rel"], p_node.id, m_node.id))
            for item in row["franchise_links"]:
                if item["node"] is None or item["rel"] is None:
                    continue
                f_node = _to_graph_node(item["node"])
                subgraph.add_node(f_node)
                start_id, end_id = _resolve_rel_endpoints(item["rel"], row["m"], item["node"])
                subgraph.add_edge(_to_graph_edge(item["rel"], start_id, end_id))

        return subgraph

    def fetch_shortest_path(
        self,
        entity_a: str,
        entity_b: str,
        max_hops: int = 6,
    ) -> Subgraph:
        """Find the shortest relationship chain between two people or movies."""
        hops = max(2, min(int(max_hops), 8))
        cypher = f"""
        MATCH (a)
        WHERE (a:Person AND toLower(a.name) CONTAINS toLower($entity_a))
           OR (a:Movie AND toLower(a.title) CONTAINS toLower($entity_a))
        WITH a
        ORDER BY CASE
            WHEN toLower(coalesce(a.name, a.title)) = toLower($entity_a) THEN 0
            ELSE 1
        END
        LIMIT 1
        MATCH (b)
        WHERE (b:Person AND toLower(b.name) CONTAINS toLower($entity_b))
           OR (b:Movie AND toLower(b.title) CONTAINS toLower($entity_b))
        WITH a, b
        ORDER BY CASE
            WHEN toLower(coalesce(b.name, b.title)) = toLower($entity_b) THEN 0
            ELSE 1
        END
        LIMIT 1
        MATCH path = shortestPath((a)-[*..{hops}]-(b))
        RETURN path
        """
        subgraph = Subgraph()
        try:
            with self._driver.session(database=self.database) as session:
                record = session.run(cypher, entity_a=entity_a, entity_b=entity_b).single()
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jUnavailableError(f"Shortest-path query failed: {exc}") from exc

        if not record or not record["path"]:
            return subgraph

        path: Path = record["path"]
        id_map: dict[str, str] = {}
        chain_parts: list[str] = []

        for node in path.nodes:
            g_node = _to_graph_node(node)
            subgraph.add_node(g_node)
            id_map[node.element_id] = g_node.id

        for rel in path.relationships:
            start_id = id_map[rel.start_node.element_id]  # type: ignore[union-attr]
            end_id = id_map[rel.end_node.element_id]  # type: ignore[union-attr]
            subgraph.add_edge(_to_graph_edge(rel, start_id, end_id))
            src_name = _display_name(subgraph.nodes[start_id])
            dst_name = _display_name(subgraph.nodes[end_id])
            chain_parts.append(f"{src_name} -[{rel.type}]-> {dst_name}")

        subgraph.shortest_path_summary = chain_parts
        return subgraph

    def expand_node(self, node_id: str, limit: int = 20) -> Subgraph:
        """Fetch 1-hop neighbors for Rabbit Hole node expansion."""
        cypher = """
        MATCH (n)
        WHERE n.tconst = $node_id
           OR n.nconst = $node_id
           OR ('col:' + toString(n.id)) = $node_id
        MATCH (n)-[r]-(neighbor)
        RETURN n, r, neighbor
        LIMIT $limit
        """
        subgraph = Subgraph()
        try:
            with self._driver.session(database=self.database) as session:
                rows = list(session.run(cypher, node_id=node_id, limit=limit))
        except (ServiceUnavailable, Neo4jError) as exc:
            raise Neo4jUnavailableError(f"Node expansion failed: {exc}") from exc

        for row in rows:
            n_node = _to_graph_node(row["n"])
            nb_node = _to_graph_node(row["neighbor"])
            rel = row["r"]
            subgraph.add_node(n_node)
            subgraph.add_node(nb_node)
            start_id, end_id = _resolve_rel_endpoints(rel, row["n"], row["neighbor"])
            subgraph.add_edge(_to_graph_edge(rel, start_id, end_id))

        return subgraph


def _resolve_rel_endpoints(rel: Relationship, node_a: Node, node_b: Node) -> tuple[str, str]:
    id_a = _node_business_id(node_a)
    id_b = _node_business_id(node_b)
    if rel.start_node is not None and rel.start_node.element_id == node_b.element_id:
        return id_b, id_a
    return id_a, id_b


def _display_name(node: GraphNode) -> str:
    return str(node.properties.get("title") or node.properties.get("name") or node.id)
