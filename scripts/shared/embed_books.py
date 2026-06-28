"""
Script:   embed_books.py
Phase:    A (shared setup)

Purpose
-------
Stage 2 of 2 (Room scope: Postgres + Neo4j only -- the Multimodal/Mongo room
and its CLIP embeddings were dropped to avoid the torch/sentence-transformers
download in the lab environment). Produces a single embedding set from
data/raw/books.json:
  - ollama_text_embeddings.npy (384-dim) -- used by BOTH remaining rooms
    (Room 1/Postgres and Room 2/Neo4j), since both reason about text
    semantic similarity over the same embedding space.

Outputs
-------
- data/processed/ollama_text_embeddings.npy
- data/processed/embedding_index.json   -- row i -> book_id (CRITICAL, see Gotchas)

Gotchas
-------
- .npy arrays carry NO labels. Row order is everything -- this script always
  iterates over sorted(book_ids), so reruns produce the same row order every
  time. Without this, re-running after a re-scrape could silently shift which
  row corresponds to which book.
- Ollama must be reachable at OLLAMA_HOST:11434 with the all-minilm model
  already pulled (`docker compose exec ollama ollama pull all-minilm`) --
  this script does not pull the model itself, it only calls the embeddings
  endpoint.
- all-minilm has a small context window. A book description long enough to
  exceed it makes Ollama return a 500 with
  "the input length exceeds the context length" -- confirmed, this is a
  real failure hit during development, not a hypothetical. Fixed by
  truncating text to MAX_INPUT_CHARS before sending it to Ollama. This is a
  character-count truncation, not a token-count one (Ollama's API doesn't
  expose a tokenizer call to measure exactly), so MAX_INPUT_CHARS is set
  conservatively low to stay under the context limit even for
  token-dense text -- it trades a small amount of embedding fidelity on
  unusually long descriptions for never hitting this error again.
- A 500 from /api/embeddings discards its real cause if you let
  raise_for_status() handle it -- this script instead checks resp.ok and
  re-raises with Ollama's actual response body attached, so both this
  failure mode and the model-not-pulled failure mode are visible instead of
  a bare HTTPError.
"""

from __future__ import annotations
import json, os
import numpy as np
import requests
from typing import Dict, Any, List
from rich.console import Console
from rich.table import Table

console = Console()

BOOKS_JSON = "data/raw/books.json"
OUT_DIR = "data/processed"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "localhost")
OLLAMA_MODEL = "all-minilm"
# Conservative character cap to stay under all-minilm's context window --
# see module Gotchas. Character count, not token count, since Ollama's API
# doesn't expose a way to measure tokens before sending the request.
MAX_INPUT_CHARS = 1500


def embed_text_ollama(text: str) -> np.ndarray:
    """Embed text via Ollama's REST API.

    Args:
        text: Text to embed. Truncated to MAX_INPUT_CHARS first if longer --
            see module Gotchas for why.

    Returns:
        1D numpy array, 384-dim for all-minilm.

    Raises:
        RuntimeError: If Ollama returns a non-2xx response. The message
            includes Ollama's own error body (e.g. "model 'all-minilm' not
            found, try pulling it first", or a context-length error) instead
            of a bare HTTPError, since both of those are common here and
            otherwise invisible.
    """
    truncated = text[:MAX_INPUT_CHARS]
    resp = requests.post(
        f"http://{OLLAMA_HOST}:11434/api/embeddings",
        json={"model": OLLAMA_MODEL, "prompt": truncated},
    )
    if not resp.ok:
        raise RuntimeError(
            f"Ollama embeddings call failed ({resp.status_code}) for model "
            f"'{OLLAMA_MODEL}' at {OLLAMA_HOST}:11434 -- response body: {resp.text!r}. "
            f"If this says the model wasn't found, run: "
            f"docker compose exec ollama ollama pull {OLLAMA_MODEL}"
        )
    return np.array(resp.json()["embedding"])


def embed_books(books: Dict[str, Any]):
    """Embed every book's description, in deterministic row order.

    Args:
        books: The full books dict, as loaded from data/raw/books.json.

    Returns:
        Tuple of (ollama_text_embs, book_ids) -- parallel array/list, same
        length and row order.
    """
    book_ids: List[str] = sorted(books.keys())  # deterministic order, every run

    ollama_text_embs = []
    for book_id in book_ids:
        record = books[book_id]
        ollama_text_embs.append(embed_text_ollama(record["description"][:500]))

    return np.array(ollama_text_embs), book_ids


def save_embeddings(ollama_text, book_ids: List[str]) -> None:
    """Save the embedding array + the row->book_id alignment file."""
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(f"{OUT_DIR}/ollama_text_embeddings.npy", ollama_text)
    with open(f"{OUT_DIR}/embedding_index.json", "w") as f:
        json.dump({"row_to_book_id": book_ids}, f, indent=2)


def print_embedding_summary(ollama_text, book_ids: List[str]) -> None:
    """Print a formatted summary of the embedding stage's output."""
    console.print(
        f"\n[bold green]✓[/bold green] Embedded [bold]{len(book_ids)}[/bold] books.\n"
    )

    table = Table(title="Embedding shapes")
    table.add_column("Array", style="cyan")
    table.add_column("Shape", style="green")
    table.add_row("ollama_text_embeddings", str(ollama_text.shape))
    console.print(table)
    console.print(f"Row 0 -> book_id [bold]{book_ids[0]}[/bold] (alignment check)")


if __name__ == "__main__":
    with open(BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)

    ollama_text, book_ids = embed_books(books)
    save_embeddings(ollama_text, book_ids)
    print_embedding_summary(ollama_text, book_ids)
