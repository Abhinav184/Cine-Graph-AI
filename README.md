<div align="center">

# 🎬 Cine-Graph AI

**Hybrid GraphRAG Movie Intelligence Engine — 100% Free, Local-LLM + Cloud Knowledge Graph**

*Ask natural-language questions about directors, actors, composers, sequels, or plot themes—get a grounded streaming briefing on the left and a live, deterministic Cytoscape.js knowledge graph on the right.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Neo4j AuraDB](https://img.shields.io/badge/Neo4j-AuraDB_Free-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/cloud/aura-free/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)

</div>

---

## Preview

<p align="center">
  <img src="Screenshots/Knowledge-Graph-response.png" alt="Cine-Graph AI Home Screen" width="100%" />
</p>

---

## Why Cine-Graph AI?

Most LLM-based knowledge graph demos ask the language model to *generate* the graph JSON on the fly—leading to slow responses and hallucinated connections. **Cine-Graph AI** separates retrieval from generation:

1. **Deterministic Graph Retrieval:** Parameterized Cypher queries pull real, verified relationships (`DIRECTED`, `ACTED_IN`, `COMPOSED_BY`, `PART_OF_COLLECTION`, `SEQUEL_OF`) straight from **Neo4j AuraDB**.
2. **Semantic Plot Search:** 768-dimensional vector embeddings (`nomic-embed-text`) stored in Neo4j match fuzzy thematic queries like *"movies about dreams or memory."*
3. **Grounded Local Streaming:** A local **Ollama** model (`qwen3.5:4b` or `llama3.2:3b`) streams the concise briefing strictly from the retrieved subgraph—with zero paid API keys.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| **Split-Screen Sci-Fi HUD** | Minimalist *Interstellar / Tenet*-inspired dark telemetry UI built in pure Python with Streamlit, custom CSS, and `st-link-analysis`. |
| **Zero Hallucinated Graphs** | Renders the exact Neo4j subgraph returned by each query using color-coded Cytoscape.js nodes (`Movie`, `Director`, `Actor`, `Composer`, `Collection`). |
| **Rabbit Hole Expansion** | Double-click any node on the canvas (or use **EXPAND 1-HOP** in the Node Dossier Inspector) to dynamically fetch its 1-hop neighbors. |
| **Six Degrees Mode** | Toggle shortest-path search in the sidebar to trace Neo4j's `shortestPath()` between any two people or movies. |
| **Interactive Graph Filters** | Toggle Cast, Crew, Sequels & Collections, Minimum IMDb Rating, and orbital layouts (`cose`, `concentric`, `breadthfirst`, `grid`). |
| **Tuned for 8 GB Apple Silicon** | Runs Ollama natively on Metal GPU with `num_ctx=4096` and offloads the graph DB to Neo4j AuraDB Free to keep local RAM usage low. |

---

## Architecture

```text
                       ┌──────────────────────────────────────┐
                       │   Streamlit Sci-Fi HUD (app.py)      │
                       │  Left: Streaming Chat | Right: Graph │
                       └──────────────────┬───────────────────┘
                                          │
                                          ▼
                       ┌──────────────────────────────────────┐
                       │    Hybrid GraphRAG (src/graphrag.py) │
                       └──────┬───────────────────────┬───────┘
                              │                       │
              JSON Query Plan │                       │ Parameterized Cypher +
            & Grounded Stream │                       │ Vector Index Search
                              ▼                       ▼
           ┌──────────────────────────┐   ┌───────────────────────────────┐
           │   Native macOS Ollama    │   │      Neo4j AuraDB Free        │
           │  • qwen3.5:4b / llama3.2 │   │  • Movie / Person / Collection│
           │  • nomic-embed-text      │   │  • DIRECTED / ACTED_IN /      │
           │  • num_ctx capped @ 4096 │   │    COMPOSED_BY / SEQUEL_OF    │
           │  • Apple Silicon Metal   │   │  • movie_plot_embedding (768) │
           └──────────────────────────┘   └───────────────▲───────────────┘
                                                          │
                                         Offline Pipeline │ scripts/ingest.py
                                                          │
                             ┌────────────────────────────┴────────────────┐
                             │ IMDb Non-Commercial TSVs + TMDB Free API    │
                             └─────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend & Graph UI** | Streamlit + `st-link-analysis` (Cytoscape.js) + custom HUD CSS |
| **Graph & Vector Database** | Neo4j AuraDB Free (`movie_plot_embedding`, 768-dim cosine index) |
| **Local LLM & Embeddings** | Ollama (`qwen3.5:4b` or `llama3.2:3b`, `nomic-embed-text`) |
| **Data Sources** | IMDb Non-Commercial TSV Datasets + TMDB Free Developer API |
| **Config & Packaging** | Python 3.11+, Pydantic Settings, `httpx`, Docker & Docker Compose |

---

## Project Structure

```text
cine-graph-ai/
├── .streamlit/
│   └── config.toml             # Dark telemetry theme configuration
├── assets/
│   └── styles.css              # Glassmorphic Sci-Fi HUD CSS
├── data/
│   └── .gitkeep                # Local cache for IMDb TSVs & TMDB responses (gitignored)
├── Screenshots/
│   └── homescreen.png          # Application preview screenshot
├── scripts/
│   └── ingest.py               # Offline IMDb + TMDB -> Ollama embeddings -> Neo4j pipeline
├── src/
│   ├── __init__.py
│   ├── config.py               # Pydantic environment settings & structured logging
│   ├── graph_formatter.py      # Neo4j Subgraph -> Cytoscape JSON & LLM context builder
│   ├── graphrag.py             # Hybrid GraphRAG orchestrator
│   ├── neo4j_client.py         # Parameterized Cypher, vector search & shortestPath client
│   └── ollama_client.py        # Native Ollama streaming, JSON planner & embeddings client
├── app.py                      # Streamlit split-screen UI entry point
├── Dockerfile                  # Production Python 3.11-slim image (non-root user)
├── docker-compose.yml          # Connects container to host Ollama via host.docker.internal
├── requirements.txt
├── .env.example
└── LICENSE
```

---

## Free Prerequisites (No Credit Card Required)

1. **Install Ollama natively on macOS**
   Download from [ollama.com/download/mac](https://ollama.com/download/mac), launch the app, and pull the models:
   ```bash
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   ```
   *(Lighter 8 GB fallback: `ollama pull llama3.2:3b` and set `OLLAMA_CHAT_MODEL=llama3.2:3b` in `.env`.)*

   Confirm Apple Silicon Metal GPU execution:
   ```bash
   ollama run qwen3.5:4b "Ping"
   ollama ps
   # Confirm PROCESSOR shows: 100% GPU
   ```

2. **Get a Free TMDB API Read Access Token**
   - Sign up at [themoviedb.org](https://www.themoviedb.org/) and **verify your email**.
   - Go to **Settings → API**, select **Developer**, and copy the **API Read Access Token** (JWT).

3. **Create a Free Neo4j AuraDB Instance**
   - Sign up at [console.neo4j.io](https://console.neo4j.io/) and create an **AuraDB Free** instance.
   - Save your `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`.
   - *Note:* AuraDB Free auto-pauses after 3 days of inactivity (1-click resume in the console).

---

## Quick Start

### Option A: Local Python *(Recommended for 8 GB MacBook Air)*

```bash
git clone [https://github.com/Abhinav184/Cine-Graph-AI.git](https://github.com/Abhinav184/Cine-Graph-AI.git)
cd Cine-Graph-AI

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Edit .env with your NEO4J_* credentials and TMDB_READ_ACCESS_TOKEN
```

Populate the knowledge graph (start with a fast 200-movie smoke test, then run the full catalog):

```bash
# 1. Smoke test (~200 movies)
python scripts/ingest.py --limit 200

# 2. Full curated catalog (~3,500–5,000 movies with >= 25,000 IMDb votes)
python scripts/ingest.py
```

Launch the app:

```bash
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser.

---

### Option B: Docker Compose

Keep **Ollama running natively on your host** so inference stays on your Apple Silicon GPU, then build and start the container:

```bash
cp .env.example .env
# Populate .env first

docker compose up --build -d
```

Populate the database from inside the running container:

```bash
# 1. Smoke test (~200 movies)
docker compose exec cine-graph-ai python scripts/ingest.py --limit 200

# 2. Full curated catalog
docker compose exec cine-graph-ai python scripts/ingest.py
```

Refresh **`http://localhost:8501`** once ingestion completes. `docker-compose.yml` automatically routes container requests to your host's Ollama via `http://host.docker.internal:11434`.

---

## Example Queries

- *"Tell me about Christopher Nolan's sci-fi movies and his frequent collaborators."*
- *"Which movies belong to The Dark Knight collection and how are they linked?"*
- *"Recommend cerebral movies about dreams, memory, or time manipulation."*
- *"How are Christopher Nolan and Bong Joon-ho connected?"* *(or use the **Six Degrees** toggle in the sidebar)*

---

## 8 GB MacBook Air (M2) Performance Tips

- **Keep `OLLAMA_NUM_CTX=4096`:** Caps KV-cache memory during multi-turn sessions.
- **Run ingestion offline:** Embeddings (`nomic-embed-text`, ~274 MB) are generated once and cached in Neo4j.
- **Free RAM anytime:** Run `ollama stop qwen3.5:4b` when you finish a session.
- **Prefer local Python over Docker** during active development to save ~1–2 GB of container daemon memory.

---

## Data Attribution & License

- **TMDB Attribution:** This product uses the TMDB API but is not endorsed or certified by TMDB. Movie plots, poster images, profile photos, and collection metadata are courtesy of [The Movie Database (TMDB)](https://www.themoviedb.org/) under their free non-commercial terms.
- **IMDb Data:** Information courtesy of IMDb ([https://www.imdb.com](https://www.imdb.com)). Used with permission for personal and non-commercial use via [IMDb Non-Commercial Datasets](https://datasets.imdbws.com/).
- **License:** Released under the [MIT License](LICENSE).