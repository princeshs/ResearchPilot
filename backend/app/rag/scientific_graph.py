"""Neo4j scientific graph with chunk-level provenance."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

EntityKind = Literal["Model", "Dataset", "Metric"]
RELATIONS = {"Model": "PROPOSES", "Dataset": "EVALUATED_ON", "Metric": "REPORTS_METRIC"}

ALIASES = {
    "ldm": "latent diffusion model",
    "latent diffusion": "latent diffusion model",
    "latent diffusion models": "latent diffusion model",
    "ddpm": "denoising diffusion probabilistic model",
    "denoising diffusion probabilistic models": "denoising diffusion probabilistic model",
    "ddim": "denoising diffusion implicit model",
    "denoising diffusion implicit models": "denoising diffusion implicit model",
    "fid": "frechet inception distance",
    "fréchet inception distance": "frechet inception distance",
    "ms coco": "coco",
    "microsoft coco": "coco",
}


def normalize_name(name: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", name.casefold()))


class ScientificFact(BaseModel):
    kind: EntityKind
    name: str = Field(min_length=1, max_length=160)
    chunk_id: str
    quote: str = Field(min_length=12, max_length=800)


class ScientificFacts(BaseModel):
    facts: list[ScientificFact] = Field(default_factory=list)


class EntityCanonicalizer:
    def __init__(self, embed: Callable[[list[str]], Sequence[np.ndarray]]) -> None:
        self.embed = embed
        self.identities: dict[tuple[EntityKind, str], str] = {}
        self.vectors: dict[EntityKind, dict[str, np.ndarray]] = {
            kind: {} for kind in ("Model", "Dataset", "Metric")
        }

    def resolve(self, kind: EntityKind, name: str) -> tuple[str, str]:
        alias = normalize_name(name)
        if not alias:
            raise ValueError("Scientific entity name needs at least one letter or number")
        normalized = ALIASES.get(alias, alias)
        existing = self.identities.get((kind, normalized))
        if existing:
            return existing, alias

        vector = np.asarray(self.embed([normalized])[0])
        norm = np.linalg.norm(vector)
        unit = vector / norm if norm else vector
        candidates = self.vectors[kind]
        # Version numbers and named size variants can be close in embedding space.
        # Require the same words (allowing reordering/plurals) before a cosine merge.
        signature = sorted(word.removesuffix("s") for word in normalized.split())
        compatible = [
            (float(unit @ other), key)
            for key, other in candidates.items()
            if signature == sorted(word.removesuffix("s") for word in key.split())
        ]
        score, key = max(compatible, default=(0.0, normalized))
        canonical = key if score >= 0.90 else normalized
        candidates.setdefault(canonical, unit)
        self.identities[kind, normalized] = canonical
        return canonical, alias


class ScientificGraph:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j") -> None:
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5)
        self.database = database

    def __enter__(self) -> ScientificGraph:
        return self

    def __exit__(self, *_: object) -> None:
        self.driver.close()

    def query(self, cypher: str, **params):
        records, _, _ = self.driver.execute_query(cypher, database_=self.database, parameters_=params)
        return records

    def initialize(self) -> None:
        for label in ("Paper", "Author", "Model", "Dataset", "Metric"):
            self.query(
                f"CREATE CONSTRAINT researchpilot_{label.lower()}_id IF NOT EXISTS "
                f"FOR (node:{label}) REQUIRE node.id IS UNIQUE"
            )

    def upsert_papers(self, papers: list[dict]) -> None:
        self.query(
            """
            UNWIND $papers AS row
            MERGE (paper:Paper {id: row.id})
            SET paper.title = row.title, paper.url = row.url
            FOREACH (name IN row.authors |
                MERGE (author:Author {id: toLower(name)})
                SET author.name = name
                MERGE (paper)-[:AUTHORED_BY]->(author))
            """,
            papers=papers,
        )
        self.query(
            """
            UNWIND $papers AS row
            UNWIND row.references AS target
            MATCH (paper:Paper {id: row.id}), (cited:Paper {id: target})
            MERGE (paper)-[:CITES]->(cited)
            """,
            papers=papers,
        )

    def upsert_facts(self, facts: list[dict]) -> None:
        for kind, relation in RELATIONS.items():
            batch = [row for row in facts if row["kind"] == kind]
            if batch:
                self.query(
                    f"""
                    UNWIND $rows AS row
                    MATCH (paper:Paper {{id: row.paper_id}})
                    MERGE (entity:{kind} {{id: row.entity_id}})
                    SET entity.name = row.entity_id,
                        entity.aliases = reduce(known = coalesce(entity.aliases, []),
                            alias IN row.aliases | CASE WHEN alias IN known THEN known
                                                        ELSE known + [alias] END)
                    MERGE (paper)-[edge:{relation} {{chunk_id: row.chunk_id}}]->(entity)
                    SET edge.page = row.page, edge.quote = row.quote
                    """,
                    rows=batch,
                )

    def candidate_chunk_ids(self, query: str, seed_papers: Sequence[str]) -> list[str]:
        words = f" {normalize_name(query)} "
        records = self.query(
            """
            MATCH (paper:Paper)-[edge:PROPOSES|EVALUATED_ON|REPORTS_METRIC]->(entity)
            WHERE any(alias IN coalesce(entity.aliases, []) + [entity.name]
                      WHERE $words CONTAINS (' ' + alias + ' '))
               OR EXISTS {
                   MATCH (seed:Paper)-[:PROPOSES|EVALUATED_ON|REPORTS_METRIC]->(entity)
                   WHERE seed.id IN $seeds AND seed <> paper
               }
               OR EXISTS {
                   MATCH (seed:Paper)-[:CITES]-(paper)
                   WHERE seed.id IN $seeds
               }
            WITH edge.chunk_id AS chunk_id, max(CASE
                WHEN any(alias IN coalesce(entity.aliases, []) + [entity.name]
                         WHERE $words CONTAINS (' ' + alias + ' ')) THEN 1 ELSE 0 END) AS direct
            RETURN chunk_id ORDER BY direct DESC, chunk_id LIMIT 25
            """,
            words=words,
            seeds=list(seed_papers),
        )
        return [record["chunk_id"] for record in records]
