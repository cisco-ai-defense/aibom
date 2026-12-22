# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0

"""DuckDB catalog access for the prebuilt knowledge base.

Uses an in-memory DuckDB connection with the catalog file ATTACHed as
read-only.  A last-segment token table enables O(S+K) hash-join lookups
instead of the previous O(S*N) ``LIKE '%suffix'`` full-scan pattern.

Precedence: DuckDB > custom.  Excluded IDs are filtered out.

A schema-v2 knowledge base can carry several versions of an SDK
(``component_catalog`` keyed by ``(id, sdk_version)``), and a large one moves
the older versions to a separate ``sdk_catalog_history`` file. Lookups then
match one version of every framework: the newest by default, or the version
chosen with :meth:`CatalogDB.select_sdk_versions`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import duckdb

from .sdk_version_resolver import canonical_package, sort_versions

LOGGER = logging.getLogger(__name__)

_CATALOG_COLS = "id, label, concept, framework, sig_name, type, catalog_label"

# File-name suffix of the older-SDK-version catalog installed next to a KB
# (``kb-<version>.duckdb`` -> ``kb-<version>.history.duckdb``).
HISTORY_SUFFIX = ".history.duckdb"


def history_path_for(db_path: Path) -> Path | None:
    """Return the installed SDK catalog history next to *db_path*, if any."""

    path = Path(db_path)
    if path.name.endswith(HISTORY_SUFFIX) or path.suffix != ".duckdb":
        return None
    candidate = path.with_name(path.name[: -len(".duckdb")] + HISTORY_SUFFIX)
    return candidate if candidate.is_file() else None


def is_excluded(name: str, patterns: List[str]) -> bool:
    """Return True if *name* suffix-matches or equals any pattern in *patterns*."""
    for pattern in patterns:
        if name.endswith(pattern) or name == pattern:
            return True
    return False


class CatalogDB:
    """Provides read-only access to the DuckDB component catalog,
    augmented with user-defined custom entries from ``.aibom.yaml``.

    The catalog file is ATTACHed read-only to an in-memory DuckDB
    connection so that temporary tables (for the last-segment token
    index) can be created without modifying the catalog file.
    """

    def __init__(self, db_path: Path, *, history_path: Path | None = None) -> None:
        self._db_path = Path(db_path)
        if not self._db_path.exists():
            raise FileNotFoundError(f"DuckDB catalog not found at {self._db_path}")

        self._custom_index: Dict[str, Dict[str, Any]] = {}
        self._excludes: List[str] = []
        self._token_table: str | None = None

        self._history_attached = False
        self._selection: Dict[str, str] = {}
        self._connection = duckdb.connect()
        try:
            self._open(history_path)
        except BaseException:
            self._connection.close()
            self._connection = None
            raise

    def _open(self, history_path: Path | None) -> None:
        safe_path = str(self._db_path).replace("'", "''")
        self._connection.execute(f"ATTACH '{safe_path}' AS kb (READ_ONLY)")

        kb_cols = {
            r[0]
            for r in self._connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_catalog = 'kb' AND table_name = 'component_catalog'"
            ).fetchall()
        }
        # A schema-v2 KB keys component_catalog by (id, sdk_version); lookups
        # then go through a view of one selected version per framework.
        self._versioned = "sdk_version" in kb_cols

        if self._versioned:
            source = "SELECT * FROM kb.component_catalog"
            if history_path is not None:
                self._attach_history(Path(history_path))
                source += " UNION ALL BY NAME SELECT * FROM hist.component_catalog"
            self._connection.execute(f"CREATE VIEW _all_components AS {source}")
            self._connection.execute(
                "CREATE TABLE _sdk_selection "
                "(framework VARCHAR, sdk_version VARCHAR NOT NULL)"
            )
            self._connection.execute(
                "CREATE VIEW component_catalog AS "
                "SELECT c.* FROM _all_components c JOIN _sdk_selection s "
                "ON c.framework IS NOT DISTINCT FROM s.framework "
                "AND c.sdk_version = s.sdk_version"
            )
            self._write_selection(self._default_selection())
        else:
            if history_path is not None:
                LOGGER.warning(
                    "Ignoring SDK catalog history %s: the KB has no SDK versions",
                    history_path,
                )
            self._connection.execute(
                "CREATE VIEW component_catalog AS SELECT * FROM kb.component_catalog"
            )

        # ``catalog_label`` is present in the legacy schema but omitted from the
        # kb-v2 schema. Project the real column when present, otherwise ``NULL``
        # so suffix lookups work against both schemas.
        catalog_label_expr = (
            "catalog_label" if "catalog_label" in kb_cols else "NULL AS catalog_label"
        )
        self._catalog_cols = (
            f"id, label, concept, framework, sig_name, type, {catalog_label_expr}"
        )
        if self._versioned:
            self._catalog_cols += ", sdk_version"

    def _attach_history(self, history_path: Path) -> None:
        if not history_path.is_file():
            raise FileNotFoundError(f"SDK catalog history not found at {history_path}")
        safe_path = str(history_path).replace("'", "''")
        self._connection.execute(f"ATTACH '{safe_path}' AS hist (READ_ONLY)")
        self._history_attached = True
        hist_cols = {
            r[0]
            for r in self._connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_catalog = 'hist' AND table_name = 'component_catalog'"
            ).fetchall()
        }
        if "sdk_version" not in hist_cols:
            raise ValueError(
                f"SDK catalog history {history_path} has no versioned "
                "component_catalog table"
            )

    def _default_selection(self) -> Dict[str, str]:
        return {
            framework: versions[-1]
            for framework, versions in self.available_sdk_versions().items()
        }

    def _write_selection(self, selection: Mapping[str, str]) -> None:
        self._connection.execute("DELETE FROM _sdk_selection")
        if selection:
            self._connection.executemany(
                "INSERT INTO _sdk_selection VALUES (?, ?)",
                sorted(selection.items(), key=lambda item: str(item[0])),
            )
        self._selection = dict(selection)
        if self._token_table is not None:
            self._connection.execute(f"DROP TABLE IF EXISTS {self._token_table}")
            self._token_table = None

    def __enter__(self) -> "CatalogDB":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.close()

    def close(self) -> None:
        """Close the DuckDB connection (idempotent)."""
        if self._connection is not None:
            aliases = ["hist", "kb"] if self._history_attached else ["kb"]
            for alias in aliases:
                try:
                    self._connection.execute(f"DETACH {alias}")
                except Exception:  # noqa: BLE001
                    pass
            self._connection.close()
            self._connection = None

    # ------------------------------------------------------------------
    # Token table management
    # ------------------------------------------------------------------

    def _ensure_token_table(self) -> str:
        """Lazily initialise the last-segment token table.

        If the catalog already ships a pre-built
        ``component_catalog_last_seg`` table (new KBs), use it directly but
        join against ``kb.component_catalog`` so stale ``label='parameter'``
        rows (only present in pre-M1 KBs) are ignored and never pollute the
        suffix index.  Otherwise build a temporary table from
        ``kb.component_catalog`` with the same guard applied.

        Returns the qualified table name to use in queries.
        """
        if self._token_table is not None:
            return self._token_table

        label_filter_sql = self._ignore_stale_parameter_sql("cc")
        build_filter_sql = self._ignore_stale_parameter_sql()

        if self._versioned:
            # A pre-built last-segment table holds every version; build the
            # index from the selected versions instead.
            self._connection.execute(
                "CREATE TEMP TABLE _last_seg AS "
                "SELECT DISTINCT id, split_part(id, '.', -1) AS last_seg "
                "FROM component_catalog "
                f"WHERE {build_filter_sql}"
            )
            self._token_table = "_last_seg"
            return self._token_table

        try:
            self._connection.execute(
                "SELECT 1 FROM kb.component_catalog_last_seg LIMIT 1"
            )
            LOGGER.debug(
                "Pre-built token table found; ignoring stale parameter rows in temp view"
            )
            self._connection.execute(
                "CREATE TEMP TABLE _last_seg AS "
                "SELECT ls.id, ls.last_seg "
                "FROM kb.component_catalog_last_seg ls "
                "JOIN kb.component_catalog cc USING (id) "
                f"WHERE {label_filter_sql}"
            )
            self._token_table = "_last_seg"
        except duckdb.CatalogException:
            LOGGER.debug("Building temp last-segment token table")
            self._connection.execute(
                "CREATE TEMP TABLE _last_seg AS "
                "SELECT id, split_part(id, '.', -1) AS last_seg "
                "FROM kb.component_catalog "
                f"WHERE {build_filter_sql}"
            )
            self._token_table = "_last_seg"

        return self._token_table

    @staticmethod
    def _ignore_stale_parameter_sql(alias: str = "") -> str:
        """SQL fragment that ignores stale ``label='parameter'`` rows.

        The server-side KB pipeline now strips parameter rows at build time, so
        a current KB never contains them and this guard is a no-op there. It is
        retained purely as a defensive fallback: if a stale KB that still
        carries parameter rows is loaded, those rows are silently ignored so
        scan output matches a current KB. Parameter rows are never top-level AI
        components and were a source of suffix-match false positives.
        """
        col = f"{alias}.label" if alias else "label"
        return f"COALESCE({col}, '') <> 'parameter'"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def versioned(self) -> bool:
        """True when the KB carries SDK versions (schema v2)."""

        return self._versioned

    def available_sdk_versions(self) -> Dict[str, List[str]]:
        """Return every framework's catalog versions, oldest first.

        Includes the attached SDK catalog history. Empty for a KB without SDK
        versions.
        """
        if not self._versioned:
            return {}
        rows = self._connection.execute(
            "SELECT DISTINCT framework, sdk_version FROM _all_components"
        ).fetchall()
        versions: Dict[str, set[str]] = {}
        for framework, sdk_version in rows:
            versions.setdefault(framework, set()).add(str(sdk_version))
        return {
            framework: sort_versions(values)
            for framework, values in sorted(
                versions.items(), key=lambda item: str(item[0])
            )
        }

    def selected_sdk_versions(self) -> Dict[str, str]:
        """Return the catalog version lookups currently match, per framework."""

        return dict(self._selection)

    def select_sdk_versions(self, selection: Mapping[str, str]) -> None:
        """Match the given frameworks against the given catalog versions.

        Frameworks not in *selection* keep their newest version. Raises
        ``ValueError`` for a framework or version the KB does not carry.
        """
        if not self._versioned:
            if selection:
                raise ValueError("The knowledge base has no SDK versions")
            return
        available = self.available_sdk_versions()
        chosen = {framework: versions[-1] for framework, versions in available.items()}
        for framework, version in selection.items():
            if version not in available.get(framework, ()):
                raise ValueError(
                    f"The knowledge base has no {framework} {version} catalog"
                )
            chosen[framework] = version
        self._write_selection(chosen)

    def sdk_package_frameworks(self) -> Dict[str, set[str]]:
        """Map each normalized PyPI package name to the frameworks it ships.

        Read from ``sdk_catalog`` (and the attached history) when present.
        """
        if not self._versioned:
            return {}
        sources = ["kb"] + (["hist"] if self._history_attached else [])
        mapping: Dict[str, set[str]] = {}
        for alias in sources:
            try:
                rows = self._connection.execute(
                    f"SELECT DISTINCT package_name, framework FROM {alias}.sdk_catalog "
                    "WHERE lower(ecosystem) = 'pypi' AND package_name IS NOT NULL "
                    "AND framework IS NOT NULL"
                ).fetchall()
            except duckdb.Error:
                LOGGER.debug("sdk_catalog not readable in %s", alias, exc_info=True)
                continue
            for package_name, framework in rows:
                mapping.setdefault(canonical_package(str(package_name)), set()).add(
                    str(framework)
                )
        return mapping

    def add_custom_entries(self, entries: List[Dict[str, Any]]) -> None:
        """Merge user-provided custom catalog entries.

        All entries are stored in the custom index.  Precedence is enforced
        at query time in ``find_components_by_suffixes``: DuckDB results are
        returned first and custom entries are only included when their ID has
        not already been seen in the DuckDB results.
        """
        for entry in entries:
            entry_id = entry.get("id")
            if not entry_id:
                continue
            self._custom_index[entry_id] = entry
            LOGGER.debug("Added custom catalog entry: %s", entry_id)

    def add_excludes(self, patterns: List[str]) -> None:
        """Register exclude patterns.  Entries whose IDs suffix-match any
        pattern will be filtered out of query results."""
        self._excludes.extend(patterns)

    def _is_excluded(self, entry_id: str) -> bool:
        """Check if *entry_id* matches any exclude pattern (suffix match)."""
        return is_excluded(entry_id, self._excludes)

    def distinct_frameworks(self) -> List[str]:
        """Return the union of framework values from DuckDB and custom entries.

        Used by KB enrichment helpers to build framework-prefix allowlists
        that recognise custom/built-in catalog supplements (e.g. Strands)
        alongside the prebuilt DuckDB snapshot.
        """
        names: set[str] = set()
        try:
            rows = self._connection.execute(
                "SELECT DISTINCT framework FROM component_catalog "
                "WHERE framework IS NOT NULL"
            ).fetchall()
            names.update(fw for (fw,) in rows if fw)
        except Exception:  # noqa: BLE001
            LOGGER.debug("distinct_frameworks DuckDB query failed", exc_info=True)

        for entry in self._custom_index.values():
            fw = entry.get("framework")
            if fw:
                names.add(fw)
        return sorted(names)

    def find_ids_in_custom_by_path_and_concept(
        self, path_segment: str, concepts: Sequence[str]
    ) -> List[str]:
        """Scan the in-memory custom index for entries whose ID contains
        *path_segment* and whose concept is in *concepts*.

        Mirrors :meth:`find_ids_by_path_and_concept` but over the custom
        index only, so pattern discovery also picks up built-in
        supplements (e.g. Strands tool/model class names).
        """
        if not concepts:
            return []
        concept_lower = {c.lower() for c in concepts}
        results: list[str] = []
        for entry_id, entry in self._custom_index.items():
            concept = (entry.get("concept") or "").lower()
            if concept in concept_lower and path_segment in entry_id:
                results.append(entry_id)
        return results

    def find_ids_by_path_and_concept(
        self, path_segment: str, concepts: Sequence[str]
    ) -> List[str]:
        """Return distinct entry IDs whose path contains *path_segment*
        and whose concept is in *concepts*."""
        if not concepts:
            return []
        placeholders = ",".join("?" for _ in concepts)
        label_filter = self._ignore_stale_parameter_sql()
        query = f"""
            SELECT DISTINCT id FROM component_catalog
            WHERE id LIKE ? AND LOWER(concept) IN ({placeholders})
              AND {label_filter}
            ORDER BY id
        """
        params: list[str] = [f"%{path_segment}%"] + [c.lower() for c in concepts]
        rows = self._connection.execute(query, params).fetchall()
        return [r[0] for r in rows]

    def find_components_by_suffixes(
        self,
        suffixes: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Return catalog entries whose IDs match any of the provided suffixes.

        Uses a two-tier strategy for O(S+K) performance:

        1. **Full-path suffixes** (contain a dot): exact ``id IN (...)`` match.
        2. **Single-token suffixes** (no dot): ``last_seg IN (...)`` hash join
           against the pre-built token table.

        Results are drawn from the DuckDB catalog and user custom entries.
        Precedence: DuckDB > custom.  Excluded IDs are filtered out.
        """
        if not suffixes:
            return []

        token_tbl = self._ensure_token_table()

        full_paths: list[str] = []
        tokens: set[str] = set()
        for s in suffixes:
            if "." in s:
                full_paths.append(s)
                tokens.add(s.rsplit(".", 1)[-1])
            else:
                tokens.add(s)

        matched_ids: set[str] = set()
        label_filter = self._ignore_stale_parameter_sql()

        if full_paths:
            rows = self._connection.execute(
                "SELECT id FROM component_catalog "
                "WHERE id IN (SELECT UNNEST(?)) "
                f"AND {label_filter}",
                [full_paths],
            ).fetchall()
            matched_ids.update(r[0] for r in rows)

        if tokens:
            token_list = list(tokens)
            rows = self._connection.execute(
                f"SELECT DISTINCT id FROM {token_tbl} "
                "WHERE last_seg IN (SELECT UNNEST(?))",
                [token_list],
            ).fetchall()
            matched_ids.update(r[0] for r in rows)

        if matched_ids:
            id_list = list(matched_ids)
            cursor = self._connection.execute(
                f"SELECT {self._catalog_cols} FROM component_catalog "
                "WHERE id IN (SELECT UNNEST(?)) "
                f"AND {label_filter} "
                "ORDER BY id",
                [id_list],
            )
            columns = [desc[0] for desc in cursor.description]
            db_results = [dict(zip(columns, row)) for row in cursor.fetchall()]
        else:
            db_results = []

        seen_ids = {row["id"] for row in db_results}

        for s in suffixes:
            for entry_id, entry in self._custom_index.items():
                if entry_id not in seen_ids and self._custom_entry_matches_suffix(
                    entry_id, s
                ):
                    db_results.append(entry)
                    seen_ids.add(entry_id)

        if self._excludes:
            db_results = [r for r in db_results if not self._is_excluded(r["id"])]

        return db_results

    @staticmethod
    def _custom_entry_matches_suffix(entry_id: str, suffix: str) -> bool:
        """Mirror the two-tier SQL matching for custom (in-memory) entries.

        * Full-path suffixes (contain a dot) must match as an ``endswith``
          exact path suffix.
        * Single-token suffixes match only the last segment of the ID.
        This mirrors ``find_components_by_suffixes``' DuckDB behaviour so
        custom entries do not get picked up by unrelated suffixes.
        """
        if "." in suffix:
            return entry_id == suffix or entry_id.endswith("." + suffix)
        last_seg = entry_id.rsplit(".", 1)[-1]
        return last_seg == suffix
