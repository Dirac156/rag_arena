from __future__ import annotations
import json
import numpy as np
import os
from typing import Dict, List, Any
from neo4j import GraphDatabase
from rich.console import Console
from rich.table import Table

console = Console()

BOOKS_JSON = "data/raw/books.json"
EMBEDDINGS_NPY = "data/processed/ollama_text_embeddings.npy"
EMBEDDING_INDEX = "data/processed/embedding_index.json"

NEO4J_URI = f"bolt://{os.environ.get('NEO4J_HOST', 'localhost')}:7687"
NEO4J_AUTH = ("neo4j", "ragpass123")


def get_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)


def ensure_vector_index(driver, dim: int) -> None:
    with driver.session() as session:
        session.run(
            f"""
            CREATE VECTOR INDEX book_embeddings IF NOT EXISTS
            FOR (b:Book) ON (b.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}
        """
        )


def load_books(driver, books: Dict[str, Any], embeddings: np.ndarray, book_ids: List[str]) -> int:
    with driver.session() as session:
        for i, book_id in enumerate(book_ids):
            record = books[book_id]
            session.run(
                """
                MERGE (b:Book {id: $id})
                SET b.title = $title, b.description = $description, b.embedding = $embedding
                MERGE (c:Category {name: $category})
                MERGE (b)-[:BELONGS_TO]->(c)
                """,
                id=int(book_id),
                title=record["title"],
                description=record["description"],
                embedding=embeddings[i].tolist(),
                category=record["category"],
            )
    return len(book_ids)


def print_load_summary(driver, n_loaded: int) -> None:
    console.print(f"\n[bold green]OK[/bold green] Upserted [bold]{n_loaded}[/bold] books into Neo4j.\n")
    with driver.session() as session:
        result = session.run(
            "MATCH (b:Book)-[:BELONGS_TO]->(c:Category) RETURN b.id, b.title, c.name LIMIT 5"
        )
        rows = list(result)
    table = Table(title="Sample :Book -[:BELONGS_TO]-> :Category")
    table.add_column("ID", style="dim")
    table.add_column("Title", style="cyan")
    table.add_column("Category", style="magenta")
    for row in rows:
        table.add_row(str(row["b.id"]), row["b.title"], row["c.name"])
    console.print(table)


if __name__ == "__main__":
    with open(BOOKS_JSON, "r", encoding="utf-8") as f:
        books = json.load(f)
    embeddings = np.load(EMBEDDINGS_NPY)
    with open(EMBEDDING_INDEX, "r") as f:
        book_ids = json.load(f)["row_to_book_id"]
    driver = get_driver()
    ensure_vector_index(driver, dim=embeddings.shape[1])
    n = load_books(driver, books, embeddings, book_ids)
    print_load_summary(driver, n)
    driver.close()
