# RAG Arena

A hands-on lab comparing two RAG retrieval strategies against the same dataset, run entirely locally — no cloud accounts required.

| Room | Backend | Strategy |
|------|---------|----------|
| **Naive Vector** | PostgreSQL + pgvector | Cosine similarity over dense embeddings |
| **Graph RAG** | Neo4j | Vector entry point + graph traversal |

MongoDB is included as a logging-only store for pipeline trace logs. It is **not** a retrieval room.

---

## Architecture

```
books.toscrape.com
       │  Stage 1: scrape
       ▼
data/raw/books.json
       │  Stage 2: embed (Ollama all-minilm)
       ▼
data/processed/*.npy
       │  Stage 3: load
       ├──► PostgreSQL (pgvector)
       └──► Neo4j
       │  Stage 4: retrieve
       └──► cli.py retrieve --room <postgres|neo4j> --query "..."
```

---

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and Docker Compose
- Python 3.11+

---

## Quick start

### 1. Start the infrastructure

```bash
docker compose up -d
```

This starts PostgreSQL, Neo4j, MongoDB, Ollama, and the app container.

### 2. Pull the embedding model

```bash
docker compose exec ollama ollama pull all-minilm
```

Only needed once; the model is cached in a Docker volume across restarts.

### 3. Run the pipeline

From the repo root, run each stage in order:

```bash
# Stage 1 — scrape books.toscrape.com
python cli.py scrape

# Stage 2 — generate embeddings
python cli.py embed

# Stage 3 — load both rooms
python cli.py load --room all

# Stage 4 — retrieve
python cli.py retrieve --room postgres --query "a magical kingdom" --top-k 5
python cli.py retrieve --room neo4j   --query "a magical kingdom" --top-k 5
```

> **Important:** always run `cli.py` from the repo root. All scripts resolve paths like `data/raw/books.json` relative to the working directory.

---

## CLI reference

```
python cli.py scrape
python cli.py embed
python cli.py load   --room <postgres|neo4j|all>
python cli.py retrieve --room <postgres|neo4j> --query TEXT [--top-k N] [--expand-limit N]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--top-k` | `5` | Number of results to return |
| `--expand-limit` | `5` | Neo4j only — max graph hops from the entry node |

---

## Project layout

```
.
├── cli.py                        # Single entry point for the whole pipeline
├── docker-compose.yml            # PostgreSQL, Neo4j, MongoDB, Ollama, app
├── Dockerfile                    # App container (Python 3.11-slim)
├── requirements.txt
├── data/
│   ├── raw/books.json            # Scrape output (generated, not committed)
│   └── processed/                # Embeddings (generated, not committed)
│       ├── ollama_text_embeddings.npy
│       └── embedding_index.json
├── logs/                         # Monitor step trace logs
└── scripts/
    ├── shared/
    │   ├── scrape_books.py       # Stage 1
    │   ├── embed_books.py        # Stage 2
    │   └── monitoring.py        # @monitor_step decorator → MongoDB logs
    ├── naive_vector/
    │   ├── load_postgres.py      # Stage 3 (Room 1)
    │   └── retrieve_postgres.py  # Stage 4 (Room 1)
    └── graph_rag/
        ├── load_neo4j.py         # Stage 3 (Room 2)
        └── retrieve_neo4j.py     # Stage 4 (Room 2)
```

---

## Services and ports

| Service | Port | Notes |
|---------|------|-------|
| PostgreSQL | `5432` | DB: `rag_naive`, user: `rag`, pass: `ragpass` |
| Neo4j Browser | `7474` | `http://localhost:7474` — inspect the graph visually |
| Neo4j Bolt | `7687` | Used by the Python driver |
| MongoDB | `27017` | Trace logs only |
| Ollama | `11434` | Embedding server |

> Credentials are dev-only. Do not use in production.

---

## How the two rooms differ

**Naive Vector (PostgreSQL)**  
Embeds the query with Ollama, then runs a `<=>` cosine distance query against the `pgvector` index. Fast and simple — the baseline every RAG system is compared against.

**Graph RAG (Neo4j)**  
Books are nodes; category and related-book relationships are edges. Retrieval finds the closest embedding match as an entry node, then walks the graph outward. This surfaces semantically adjacent books that a pure vector search would miss.
