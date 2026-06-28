from __future__ import annotations
import psycopg2
import json
import numpy as np
import os
from typing import Dict, List, Any
from rich.console import Console
from rich.table import Table

console = Console()

BOOKS_JSON = "data/raw/books.json"
EMBEDDINGS_NPY = "data/processed/ollama_text_embeddings.npy"
EMBEDDING_INDEX = "data/processed/embedding_index.json"


def get_connection():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        dbname="rag_naive", user="rag", password="ragpass",
    )


def ensure_schema(conn, dim: int) -> None:
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS books (
            id INT PRIMARY KEY, title TEXT, description TEXT, embedding VECTOR({dim})
        );
    """)
    conn.commit()


def load_books(conn, books: Dict[str, Any], embeddings: np.ndarray, book_ids: List[str]) -> int:
    cur = conn.cursor()
    for i, book_id in enumerate(book_ids):
        record = books[book_id]
        cur.execute(
            """
            INSERT INTO books (id, title, description, embedding)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
                SET title = EXCLUDED.title,
                    description = EXCLUDED.description,
                    embedding = EXCLUDED.embedding;
            """,
            (int(book_id), record["title"], record["description"], embeddings[i].tolist()),
        )
    conn.commit()
    return len(book_ids)


def print_load_summary(conn, n_loaded: int) -> None:
    console.print(f"\n[bold green]OK[/bold green] Upserted [bold]{n_loaded}[/bold] books into Postgres.\n")
    cur = conn.cursor()
    cur.execute("SELECT id, title FROM books ORDER BY id LIMIT 5;")
    rows = cur.fetchall()
    table = Table(title="Sample rows now in `books`")
    table.add_column("ID", style="dim")
    table.add_column("Title", style="cyan")
    for row_id, title in rows:
        table.add_row(str(row_id), title)
    console.print(table)


if __name__ == "__main__":
    with open(BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)
    embeddings = np.load(EMBEDDINGS_NPY)
    with open(EMBEDDING_INDEX, "r") as f:
        book_ids = json.load(f)["row_to_book_id"]
    conn = get_connection()
    ensure_schema(conn, dim=embeddings.shape[1])
    n = load_books(conn, books, embeddings, book_ids)
    print_load_summary(conn, n)
