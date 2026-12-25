"""Offline ingestion pipeline: IMDb TSVs + TMDB API -> Ollama embeddings -> Neo4j AuraDB Free."""

from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import json
import logging
import sys
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm import tqdm

# Allow running directly as `python scripts/ingest.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings, setup_logging
from src.neo4j_client import Neo4jClient
from src.ollama_client import OllamaClient

logger = logging.getLogger("cine_graph.ingest")

IMDB_BASE_URL = "https://datasets.imdbws.com"
IMDB_FILES = (
    "title.ratings.tsv.gz",
    "title.basics.tsv.gz",
    "title.crew.tsv.gz",
    "title.principals.tsv.gz",
    "name.basics.tsv.gz",
)
TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
DATA_DIR = PROJECT_ROOT / "data"
TMDB_CACHE_PATH = DATA_DIR / "tmdb_cache.json"

MAX_ACTORS_PER_MOVIE = 6
MAX_COMPOSERS_PER_MOVIE = 2


def download_imdb_datasets(data_dir: Path, force: bool = False) -> None:
    """Download IMDb non-commercial TSV.gz datasets with local caching."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), follow_redirects=True) as client:
        for filename in IMDB_FILES:
            dest = data_dir / filename
            if dest.exists() and dest.stat().st_size > 0 and not force:
                logger.info("Using cached IMDb dataset: %s", dest.name)
                continue

            url = f"{IMDB_BASE_URL}/{filename}"
            logger.info("Downloading %s ...", url)
            tmp_dest = dest.with_suffix(".tmp")
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with (
                    tmp_dest.open("wb") as fh,
                    tqdm(
                        total=total,
                        unit="B",
                        unit_scale=True,
                        desc=filename,
                        leave=False,
                    ) as bar,
                ):
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        bar.update(len(chunk))
            tmp_dest.replace(dest)
            logger.info("Saved %s", dest.name)


def _iter_tsv_gz(path: Path):
    """Stream rows from a gzipped IMDb TSV file cleanly."""
    with gzip.open(path, mode="rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        yield from reader


def extract_filtered_imdb_data(
    data_dir: Path,
    min_votes: int,
    limit: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Filter IMDb TSVs down to high-signal feature movies and their key cast/crew."""
    logger.info("Step 1/5: Scanning title.ratings.tsv.gz (min_votes=%d)...", min_votes)
    ratings: dict[str, tuple[float, int]] = {}
    for row in _iter_tsv_gz(data_dir / "title.ratings.tsv.gz"):
        try:
            votes = int(row["numVotes"])
            if votes >= min_votes:
                ratings[row["tconst"]] = (float(row["averageRating"]), votes)
        except (KeyError, ValueError):
            continue
    logger.info("Found %d titles meeting vote threshold.", len(ratings))

    logger.info("Step 2/5: Filtering feature movies in title.basics.tsv.gz...")
    movies: dict[str, dict[str, Any]] = {}
    for row in _iter_tsv_gz(data_dir / "title.basics.tsv.gz"):
        tconst = row.get("tconst", "")
        if tconst not in ratings:
            continue
        if row.get("titleType") != "movie" or row.get("isAdult") == "1":
            continue
        rating_val, votes_val = ratings[tconst]
        start_year = row.get("startYear", "\\N")
        genres_raw = row.get("genres", "\\N")
        movies[tconst] = {
            "tconst": tconst,
            "title": row.get("primaryTitle") or row.get("originalTitle") or tconst,
            "year": int(start_year) if start_year.isdigit() else None,
            "rating": rating_val,
            "votes": votes_val,
            "genres": [] if genres_raw == "\\N" else [g.strip() for g in genres_raw.split(",") if g.strip()],
            "overview": "",
            "poster_url": None,
            "collection": None,
        }

    if limit is not None and len(movies) > limit:
        top_ids = sorted(movies.keys(), key=lambda tid: movies[tid]["votes"], reverse=True)[:limit]
        movies = {tid: movies[tid] for tid in top_ids}

    logger.info("Selected %d feature movies.", len(movies))

    logger.info("Step 3/5: Extracting directors from title.crew.tsv.gz...")
    relationships: list[dict[str, Any]] = []
    needed_people: set[str] = set()
    person_roles: dict[str, set[str]] = {}

    for row in _iter_tsv_gz(data_dir / "title.crew.tsv.gz"):
        tconst = row.get("tconst", "")
        if tconst not in movies:
            continue
        directors_raw = row.get("directors", "\\N")
        if directors_raw and directors_raw != "\\N":
            for nconst in directors_raw.split(","):
                nconst = nconst.strip()
                if not nconst:
                    continue
                needed_people.add(nconst)
                person_roles.setdefault(nconst, set()).add("Director")
                relationships.append(
                    {"nconst": nconst, "tconst": tconst, "type": "DIRECTED", "characters": None}
                )

    logger.info("Step 4/5: Extracting top cast & composers from title.principals.tsv.gz...")
    actor_counts: dict[str, int] = {}
    composer_counts: dict[str, int] = {}

    for row in _iter_tsv_gz(data_dir / "title.principals.tsv.gz"):
        tconst = row.get("tconst", "")
        if tconst not in movies:
            continue
        category = row.get("category", "")
        nconst = row.get("nconst", "").strip()
        if not nconst:
            continue

        if category in ("actor", "actress"):
            if actor_counts.get(tconst, 0) >= MAX_ACTORS_PER_MOVIE:
                continue
            actor_counts[tconst] = actor_counts.get(tconst, 0) + 1
            needed_people.add(nconst)
            person_roles.setdefault(nconst, set()).add("Actor")
            characters = _clean_characters(row.get("characters", "\\N"))
            relationships.append(
                {"nconst": nconst, "tconst": tconst, "type": "ACTED_IN", "characters": characters}
            )
        elif category == "composer":
            if composer_counts.get(tconst, 0) >= MAX_COMPOSERS_PER_MOVIE:
                continue
            composer_counts[tconst] = composer_counts.get(tconst, 0) + 1
            needed_people.add(nconst)
            person_roles.setdefault(nconst, set()).add("Composer")
            relationships.append(
                {"nconst": nconst, "tconst": tconst, "type": "COMPOSED_BY", "characters": None}
            )

    logger.info("Step 5/5: Resolving %d unique people in name.basics.tsv.gz...", len(needed_people))
    people: dict[str, dict[str, Any]] = {}
    for row in _iter_tsv_gz(data_dir / "name.basics.tsv.gz"):
        nconst = row.get("nconst", "")
        if nconst not in needed_people:
            continue
        birth_year = row.get("birthYear", "\\N")
        roles = sorted(person_roles.get(nconst, {"Person"}))
        people[nconst] = {
            "nconst": nconst,
            "name": row.get("primaryName") or nconst,
            "birth_year": int(birth_year) if birth_year.isdigit() else None,
            "role": ", ".join(roles),
            "roles": roles,
            "profile_url": None,
        }

    valid_relationships = [r for r in relationships if r["nconst"] in people]
    logger.info(
        "IMDb extraction complete: %d movies, %d people, %d credit relationships.",
        len(movies),
        len(people),
        len(valid_relationships),
    )
    return movies, people, valid_relationships


def _clean_characters(raw: str) -> str | None:
    if not raw or raw == "\\N":
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return ", ".join(str(c).strip() for c in parsed if str(c).strip())
    except json.JSONDecodeError:
        pass
    return raw.strip("[]\"' ")


class _TMDBRateLimitError(Exception):
    """Trigger tenacity backoff on HTTP 429 or transient 5xx."""


@retry(
    retry=retry_if_exception_type((_TMDBRateLimitError, httpx.TransportError)),
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(4),
    reraise=True,
)
async def _tmdb_get(client: httpx.AsyncClient, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = await client.get(path, params=params)
    if resp.status_code == 429 or resp.status_code >= 500:
        raise _TMDBRateLimitError(f"TMDB status {resp.status_code}")
    if resp.status_code == 404:
        return {}
    resp.raise_for_status()
    return resp.json()


async def enrich_with_tmdb(
    movies: dict[str, dict[str, Any]],
    people: dict[str, dict[str, Any]],
    token: str,
    concurrency: int = 8,
) -> None:
    """Enrich movies (overview, poster, collection) and top people via TMDB API with disk caching."""
    if not token:
        logger.warning("TMDB_READ_ACCESS_TOKEN not set; skipping TMDB enrichment.")
        return

    cache: dict[str, Any] = {"movies": {}, "people": {}}
    if TMDB_CACHE_PATH.exists():
        try:
            cache = json.loads(TMDB_CACHE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {"movies": {}, "people": {}}

    movie_cache: dict[str, Any] = cache.setdefault("movies", {})
    people_cache: dict[str, Any] = cache.setdefault("people", {})
    semaphore = asyncio.Semaphore(concurrency)

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    async with httpx.AsyncClient(
        base_url=TMDB_API_BASE,
        headers=headers,
        timeout=httpx.Timeout(20.0, connect=8.0),
    ) as client:

        async def enrich_one_movie(tconst: str) -> None:
            if tconst in movie_cache:
                return
            async with semaphore:
                try:
                    found = await _tmdb_get(
                        client,
                        f"/find/{tconst}",
                        params={"external_source": "imdb_id"},
                    )
                    results = found.get("movie_results") or []
                    if not results:
                        movie_cache[tconst] = {}
                        return
                    tmdb_id = results[0].get("id")
                    details = await _tmdb_get(client, f"/movie/{tmdb_id}")
                    collection = details.get("belongs_to_collection")
                    movie_cache[tconst] = {
                        "overview": (details.get("overview") or "").strip(),
                        "poster_url": (
                            f"{TMDB_IMAGE_BASE}{details['poster_path']}"
                            if details.get("poster_path")
                            else None
                        ),
                        "collection": (
                            {"id": int(collection["id"]), "name": str(collection["name"])}
                            if isinstance(collection, dict) and collection.get("id")
                            else None
                        ),
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.debug("TMDB movie lookup failed for %s: %s", tconst, exc)
                    movie_cache[tconst] = {}

        pending_movies = [tconst for tconst in movies if tconst not in movie_cache]
        logger.info(
            "Enriching %d uncached movies via TMDB (%d already cached)...",
            len(pending_movies),
            len(movies) - len(pending_movies),
        )
        if pending_movies:
            tasks = [enrich_one_movie(tconst) for tconst in pending_movies]
            for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="TMDB Movies"):
                await fut

        priority_people = [
            nconst
            for nconst, p in people.items()
            if ("Director" in p["roles"] or "Composer" in p["roles"]) and nconst not in people_cache
        ][:800]

        async def enrich_one_person(nconst: str) -> None:
            async with semaphore:
                try:
                    found = await _tmdb_get(
                        client,
                        f"/find/{nconst}",
                        params={"external_source": "imdb_id"},
                    )
                    results = found.get("person_results") or []
                    if not results:
                        people_cache[nconst] = {}
                        return
                    profile = results[0].get("profile_path")
                    people_cache[nconst] = {
                        "profile_url": f"{TMDB_IMAGE_BASE}{profile}" if profile else None
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.debug("TMDB person lookup failed for %s: %s", nconst, exc)
                    people_cache[nconst] = {}

        if priority_people:
            logger.info("Fetching TMDB profile URLs for %d key directors/composers...", len(priority_people))
            tasks = [enrich_one_person(nc) for nc in priority_people]
            for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="TMDB People"):
                await fut

    TMDB_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    for tconst, m in movies.items():
        enriched = movie_cache.get(tconst) or {}
        m["overview"] = enriched.get("overview") or ""
        m["poster_url"] = enriched.get("poster_url")
        m["collection"] = enriched.get("collection")

    for nconst, p in people.items():
        enriched = people_cache.get(nconst) or {}
        p["profile_url"] = enriched.get("profile_url")


def generate_movie_embeddings(
    movies: dict[str, dict[str, Any]],
    ollama: OllamaClient,
    batch_size: int = 16,
) -> None:
    """Generate 768-dim Ollama plot embeddings in low-memory batches."""
    movie_list = list(movies.values())
    logger.info(
        "Generating embeddings for %d movies via %s (batch_size=%d)...",
        len(movie_list),
        ollama.embed_model,
        batch_size,
    )
    for idx in tqdm(range(0, len(movie_list), batch_size), desc="Ollama Embeddings"):
        batch = movie_list[idx : idx + batch_size]
        texts = [
            (
                f"Title: {m['title']} ({m.get('year') or 'Unknown'})\n"
                f"Genres: {', '.join(m.get('genres') or [])}\n"
                f"Plot: {m.get('overview') or 'No plot summary available.'}"
            )
            for m in batch
        ]
        vectors = ollama.embed_batch(texts)
        for movie, vec in zip(batch, vectors, strict=True):
            movie["embedding"] = vec


def _chunked(items: list[Any], size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def upsert_to_neo4j(
    neo4j_client: Neo4jClient,
    movies: dict[str, dict[str, Any]],
    people: dict[str, dict[str, Any]],
    relationships: list[dict[str, Any]],
    batch_size: int = 200,
) -> None:
    """Idempotently upsert nodes, relationships, collections, and chronological sequels."""
    driver = neo4j_client._driver
    database = neo4j_client.database

    movie_rows = list(movies.values())
    person_rows = list(people.values())

    collections_map: dict[int, dict[str, Any]] = {}
    collection_links: list[dict[str, Any]] = []
    collection_movies: dict[int, list[dict[str, Any]]] = {}

    for m in movie_rows:
        col = m.get("collection")
        if col:
            cid = int(col["id"])
            collections_map[cid] = col
            collection_links.append({"tconst": m["tconst"], "collection_id": cid})
            collection_movies.setdefault(cid, []).append(m)

    sequel_links: list[dict[str, str]] = []
    for col_films in collection_movies.values():
        dated = [f for f in col_films if f.get("year") is not None]
        dated.sort(key=lambda f: (int(f["year"]), f["title"]))
        for prev_film, next_film in zip(dated, dated[1:], strict=False):
            sequel_links.append(
                {"sequel_tconst": next_film["tconst"], "prequel_tconst": prev_film["tconst"]}
            )

    with driver.session(database=database) as session:
        logger.info("Upserting %d Movie nodes...", len(movie_rows))
        for batch in tqdm(list(_chunked(movie_rows, batch_size)), desc="Neo4j Movies"):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (m:Movie {tconst: row.tconst})
                SET m.title = row.title,
                    m.year = row.year,
                    m.rating = row.rating,
                    m.votes = row.votes,
                    m.genres = row.genres,
                    m.overview = row.overview,
                    m.poster_url = row.poster_url,
                    m.embedding = row.embedding
                """,
                rows=batch,
            )

        logger.info("Upserting %d Person nodes & role labels...", len(person_rows))
        for batch in tqdm(list(_chunked(person_rows, batch_size)), desc="Neo4j People"):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (p:Person {nconst: row.nconst})
                SET p.name = row.name,
                    p.birth_year = row.birth_year,
                    p.role = row.role,
                    p.profile_url = coalesce(row.profile_url, p.profile_url)
                FOREACH (_ IN CASE WHEN 'Director' IN row.roles THEN [1] ELSE [] END | SET p:Director)
                FOREACH (_ IN CASE WHEN 'Actor' IN row.roles THEN [1] ELSE [] END | SET p:Actor)
                FOREACH (_ IN CASE WHEN 'Composer' IN row.roles THEN [1] ELSE [] END | SET p:Composer)
                """,
                rows=batch,
            )

        for rel_type in ("DIRECTED", "ACTED_IN", "COMPOSED_BY"):
            typed_rels = [r for r in relationships if r["type"] == rel_type]
            logger.info("Upserting %d %s relationships...", len(typed_rels), rel_type)
            for batch in tqdm(list(_chunked(typed_rels, batch_size * 2)), desc=f"Neo4j {rel_type}"):
                if rel_type == "ACTED_IN":
                    session.run(
                        """
                        UNWIND $rows AS row
                        MATCH (p:Person {nconst: row.nconst})
                        MATCH (m:Movie {tconst: row.tconst})
                        MERGE (p)-[r:ACTED_IN]->(m)
                        SET r.characters = row.characters
                        """,
                        rows=batch,
                    )
                else:
                    session.run(
                        f"""
                        UNWIND $rows AS row
                        MATCH (p:Person {{nconst: row.nconst}})
                        MATCH (m:Movie {{tconst: row.tconst}})
                        MERGE (p)-[:{rel_type}]->(m)
                        """,
                        rows=batch,
                    )

        if collections_map:
            logger.info("Upserting %d Collections & %d Sequel links...", len(collections_map), len(sequel_links))
            session.run(
                """
                UNWIND $rows AS row
                MERGE (c:Collection {id: row.id})
                SET c.name = row.name
                """,
                rows=list(collections_map.values()),
            )
            for batch in _chunked(collection_links, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (m:Movie {tconst: row.tconst})
                    MATCH (c:Collection {id: row.collection_id})
                    MERGE (m)-[:PART_OF_COLLECTION]->(c)
                    """,
                    rows=batch,
                )
            for batch in _chunked(sequel_links, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (m1:Movie {tconst: row.sequel_tconst})
                    MATCH (m2:Movie {tconst: row.prequel_tconst})
                    MERGE (m1)-[:SEQUEL_OF]->(m2)
                    """,
                    rows=batch,
                )

    logger.info("Neo4j ingestion complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest IMDb + TMDB movie graph into Neo4j AuraDB Free.")
    parser.add_argument("--min-votes", type=int, default=None, help="Override MIN_IMDb_VOTES from .env")
    parser.add_argument("--limit", type=int, default=None, help="Cap total movies (useful for quick smoke test)")
    parser.add_argument("--force-download", action="store_true", help="Re-download IMDb TSV files")
    parser.add_argument("--skip-tmdb", action="store_true", help="Skip TMDB API enrichment")
    parser.add_argument("--embed-batch-size", type=int, default=16, help="Ollama embedding batch size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    min_votes = args.min_votes if args.min_votes is not None else settings.min_imdb_votes

    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        num_ctx=settings.ollama_num_ctx,
    )
    neo4j = Neo4jClient(
        uri=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )

    try:
        ok_ollama, msg_ollama = ollama.health_check()
        if not ok_ollama:
            logger.error("Ollama preflight failed: %s", msg_ollama)
            sys.exit(1)

        ok_neo4j, msg_neo4j = neo4j.health_check()
        if not ok_neo4j:
            logger.error("Neo4j preflight failed: %s", msg_neo4j)
            sys.exit(1)

        neo4j.init_schema(embedding_dimensions=settings.embedding_dimensions)
        download_imdb_datasets(DATA_DIR, force=args.force_download)

        movies, people, relationships = extract_filtered_imdb_data(
            DATA_DIR,
            min_votes=min_votes,
            limit=args.limit,
        )
        if not movies:
            logger.warning("No movies matched min_votes=%d. Lower threshold and retry.", min_votes)
            return

        if not args.skip_tmdb:
            asyncio.run(enrich_with_tmdb(movies, people, token=settings.tmdb_read_access_token))

        generate_movie_embeddings(movies, ollama=ollama, batch_size=args.embed_batch_size)
        upsert_to_neo4j(neo4j, movies, people, relationships)
        stats = neo4j.get_graph_stats()
        logger.info("Final AuraDB graph stats: %s", stats)
    finally:
        ollama.close()
        neo4j.close()


if __name__ == "__main__":
    main()
