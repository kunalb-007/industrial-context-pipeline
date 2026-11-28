"""
graph/neo4j_writer.py

Async Neo4j writer for the Industrial Context Pipeline.
Writes tag-to-equipment mappings to Neo4j AuraDB using idempotent MERGE queries.

Design rules:
  - NEVER INSERT — always MERGE. Running the pipeline twice must not create
    duplicate nodes. The SET clause updates relationship properties on re-run.
  - All database writes go through this class. No other module writes to Neo4j.
  - Async driver (neo4j.AsyncGraphDatabase) — compatible with LangGraph's
    async node functions.
  - Connection is opened once and reused. Call close() on shutdown.

Usage:
    from graph.neo4j_writer import Neo4jWriter

    writer = Neo4jWriter(uri, user, password)
    await writer.write_mapping(
        tag_name="101_TI_401A.PV",
        equipment_id="E-101A",
        instrument_id="TE-401A",
        loop_id="401",
        confidence=0.91,
        status="AUTO_VERIFIED",
        violation_flags=[],
        notes="No issues",
        evidence="TE-401A | 401 | E-101A | temperature | 0 | 280 | degC",
        unit="degC",
        variable="temperature",
    )
    await writer.close()
"""

from __future__ import annotations

import json
import os
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from datetime import datetime, timezone

from neo4j import AsyncGraphDatabase, AsyncDriver
from dotenv import load_dotenv

load_dotenv()


# ── Cypher queries ────────────────────────────────────────────────────────────
# MERGE on the unique key for each node type.
# SET on CREATE: sets created_at once.
# SET (unconditional): updates mutable fields on every run.
# This is idempotent: re-running with same inputs updates timestamps only.

_MERGE_MAPPING = """\

MERGE (t:HistorianTag {name: $tag_name})
SET t.unit = $unit,
    t.variable = $variable

MERGE (e:Equipment {id: $equipment_id})

MERGE (i:Instrument {id: $instrument_id})
SET i.loop_id = $loop_id,
    i.variable = $variable,
    i.unit = $unit

MERGE (e)-[:HAS_INSTRUMENT]->(i)

MERGE (i)-[r:MAPPED_TO_TAG]->(t)
ON CREATE SET r.created_at = $updated_at
SET r.confidence = $confidence,
    r.status = $status,
    r.violation_flags = $violation_flags,
    r.notes = $notes,
    r.evidence = $evidence,
    r.updated_at = $updated_at
"""

_SCHEMA_CONSTRAINTS = [
    "CREATE CONSTRAINT historian_tag_name IF NOT EXISTS "
    "FOR (t:HistorianTag) REQUIRE t.name IS UNIQUE",

    "CREATE CONSTRAINT equipment_id IF NOT EXISTS "
    "FOR (e:Equipment) REQUIRE e.id IS UNIQUE",

    "CREATE CONSTRAINT instrument_id IF NOT EXISTS "
    "FOR (i:Instrument) REQUIRE i.id IS UNIQUE",
]


class Neo4jWriter:
    """
    Async writer for tag-to-equipment mappings.

    Instantiate once at app startup. Reuse the same instance across all tags.
    The driver maintains a connection pool internally.
    """

    def __init__(
            self,
            uri: str | None = None,
            user: str | None = None,
            password: str | None = None,
    ) -> None:
        self._uri      = uri      or os.environ["NEO4J_URI"]
        self._user     = user     or os.environ["NEO4J_USERNAME"]
        self._password = password or os.environ["NEO4J_PASSWORD"]
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(
            self._uri, auth=(self._user, self._password)
        )
        self.database = os.getenv("NEO4J_DATABASE", "d87ea42e")

    async def setup_schema(self) -> None:
        """
        Create uniqueness constraints if they don't exist.
        Call once at startup before processing any tags.
        Safe to call repeatedly — IF NOT EXISTS prevents errors.
        """
        async with self._driver.session(database=self.database) as session:
            for cypher in _SCHEMA_CONSTRAINTS:
                await session.run(cypher)

    async def write_mapping(
            self,
            tag_name: str,
            equipment_id: str,
            confidence: float,
            status: str,
            violation_flags: list[str],
            notes: str,
            evidence: str | None = None,
            instrument_id: str | None = None,
            loop_id: str | None = None,
            unit: str = "",
            variable: str = "",
    ) -> None:
        """
        Write a single tag-to-equipment mapping to Neo4j using MERGE.

        Args:
            tag_name:        PI tag name (HistorianTag.name, unique key)
            equipment_id:    SAP equipment ID (Equipment.id, unique key)
            confidence:      Pipeline confidence score (0.0–1.0)
            status:          "AUTO_VERIFIED" | "SME_APPROVED" | "SME_REJECTED"
            violation_flags: List of flag strings from MCP tools
            notes:           Validation notes string
            evidence:        Datasheet excerpt text supporting this mapping
            instrument_id:   Instrument index ID (Instrument.id); generated if None
            loop_id:         Instrument loop number string
            unit:            Tag unit string (stored on HistorianTag and Instrument)
            variable:        Measured variable (stored on HistorianTag and Instrument)

        Note:
            If status == "SME_REJECTED" and equipment_id is None, skip the write.
            The caller (commit_to_neo4j node) handles this guard — but we also
            guard here defensively.
        """
        if not equipment_id:
            return   # Rejected tags have no equipment_id — nothing to write

        # Generate a stable instrument_id if not provided
        # Pattern: variable_type_code + loop + equipment suffix
        if instrument_id is None:
            suffix = equipment_id.replace("-", "")
            instrument_id = f"INST_{suffix}_{loop_id or 'UNK'}"

        # Serialise violation_flags as JSON string — Neo4j Free tier doesn't
        # support list properties on relationships in older versions
        flags_json = json.dumps(violation_flags)

        updated_at = datetime.now(timezone.utc).isoformat()

        async with self._driver.session(database=self.database) as session:
            await session.run(
                _MERGE_MAPPING,
                tag_name=tag_name,
                equipment_id=equipment_id,
                instrument_id=instrument_id,
                loop_id=loop_id or "",
                confidence=confidence,
                status=status,
                violation_flags=flags_json,
                notes=notes or "",
                evidence=evidence or "",
                updated_at=updated_at,
                unit=unit,
                variable=variable,
            )

    async def count_nodes(self) -> dict[str, int]:
        """Return node counts by label — used by idempotency test."""
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS cnt"
            )
            counts: dict[str, int] = {}
            async for record in result:
                counts[record["label"]] = record["cnt"]
            return counts

    async def count_relationships(self) -> int:
        """Return total MAPPED_TO_TAG relationship count — used by idempotency test."""
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                "MATCH ()-[r:MAPPED_TO_TAG]->() RETURN count(r) AS cnt"
            )
            record = await result.single()
            return record["cnt"] if record else 0

    async def close(self) -> None:
        """Close the driver connection pool. Call on app shutdown."""
        await self._driver.close()


# ── Module-level convenience factory ─────────────────────────────────────────

def build_writer() -> Neo4jWriter:
    """
    Instantiate Neo4jWriter from environment variables.
    Convenience function for use in Streamlit @st.cache_resource.

        @st.cache_resource
        def get_writer():
            return build_writer()
    """
    return Neo4jWriter()