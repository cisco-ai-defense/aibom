# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0

"""Resolve and verify a local DuckDB knowledge base file."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from rich.console import Console

from .kb.vocabulary import SCHEMA_VERSION, schema_major

_LOGGER = logging.getLogger(__name__)


class DatabaseLoadError(RuntimeError):
    """Raised when the DuckDB knowledge base cannot be loaded or verified."""


class UnsupportedDatabaseSchemaError(DatabaseLoadError):
    """Raised when the configured KB requires a newer CLI generation."""


@dataclass(frozen=True)
class ScanCatalog:
    """A validated local catalog and its report metadata."""

    path: Path
    kb_version: str = ""
    schema_version: str | int = ""
    build_type: str = ""
    sha256: str = ""

    def report_identity(self, cli_version: str) -> dict[str, str | int]:
        return {
            "kb_version": self.kb_version,
            "schema_version": self.schema_version,
            "build_type": self.build_type,
            "cli_version": cli_version,
        }


def has_catalog_override() -> bool:
    return bool(
        os.environ.get("AIBOM_DB_PATH") or os.environ.get("AIBOM_MANIFEST_PATH")
    )


def resolve_scan_catalog(
    *, refresh: bool = False, resources: ExitStack | None = None
) -> ScanCatalog | None:
    """Select a local override or resolve the V2 installation for this scan."""

    if has_catalog_override():
        manifest, manifest_path = _load_manifest()
        if os.environ.get("AIBOM_MANIFEST_PATH") and manifest is None:
            raise DatabaseLoadError(
                "AIBOM_MANIFEST_PATH does not contain a valid manifest."
            )
        values = manifest or {}
        path, digest = _ensure_manifest_database(values, manifest_path)
        # A local override can point at unrelated bytes. Only retain manifest
        # metadata if its local (uncompressed) checksum identifies this file.
        recorded = values.get("duckdb_sha256")
        if not isinstance(recorded, str) or recorded.lower() != digest:
            values = {}
        version = values.get("kb_version") or values.get("analyzer_version")
        schema = values.get("schema_version")
        build_type = values.get("build_type")
        return ScanCatalog(
            path=path,
            kb_version=version if isinstance(version, str) else "",
            schema_version=schema if isinstance(schema, (str, int)) else "",
            build_type=build_type if isinstance(build_type, str) else "",
            sha256=digest,
        )

    # Keep the dependency one-way when KBManager is initialized by callers.
    from .kb.manager import KBError, KBManager

    try:
        manager = KBManager()
        installed = manager.resolve_v2_catalog(refresh=refresh)
        if installed is None:
            return None
        path, manifest = installed
        if resources is not None:
            path = resources.enter_context(
                manager.snapshot_scan_catalog(path, manifest)
            )
    except (KBError, OSError) as exc:
        raise DatabaseLoadError(str(exc)) from exc
    return ScanCatalog(
        path=path,
        kb_version=manifest.kb_version,
        schema_version=manifest.schema_version,
        build_type=manifest.build_type,
        sha256=manifest.duckdb.sha256,
    )


def require_supported_manifest_schema(
    manifest: Optional[dict] = None,
) -> None:
    """Reject a selected manifest that requires the next CLI generation."""

    selected = manifest
    if selected is None:
        selected, _ = _load_manifest()
    manifest_schema = schema_major((selected or {}).get("schema_version"))
    if manifest_schema is not None and manifest_schema >= SCHEMA_VERSION:
        raise UnsupportedDatabaseSchemaError(
            "This knowledge base uses schema version "
            f"{(selected or {}).get('schema_version')}, which requires "
            "cisco-aibom 2.x. This 1.x CLI continues to support schema-1 "
            "knowledge bases; upgrade the CLI before using this knowledge base."
        )


def ensure_local_database(console: Optional[Console] = None) -> Path:
    """Resolve and verify the configured local DuckDB knowledge base.

    Args:
        console: Unused placeholder kept for API compatibility.

    Returns:
        Absolute path to the local DuckDB file.
    """
    del console

    manifest, manifest_path = _load_manifest()
    require_supported_manifest_schema(manifest)
    path, _ = _ensure_manifest_database(manifest or {}, manifest_path)
    return path


def _ensure_manifest_database(
    manifest: dict, manifest_path: Path | None
) -> tuple[Path, str]:
    """Resolve a local override whose checksum covers the raw DuckDB file."""

    env_db_path = os.environ.get("AIBOM_DB_PATH")
    has_env_db_path = bool(env_db_path)
    env_db_sha = os.environ.get("AIBOM_DB_SHA256")

    db_sha = env_db_sha or manifest.get("duckdb_sha256")
    if not isinstance(db_sha, str) or not db_sha or set(db_sha) == {"0"}:
        raise DatabaseLoadError(
            "duckdb_sha256 is missing. "
            "Provide a checksum via AIBOM_MANIFEST_PATH or AIBOM_DB_SHA256."
        )
    db_path_value = env_db_path if has_env_db_path else manifest.get("duckdb_file")
    if not isinstance(db_path_value, str) or not db_path_value:
        raise DatabaseLoadError(
            "AIBOM_DB_PATH/duckdb_file is not set in env or manifest.json. Configure the local DuckDB file path before running the analyzer."
        )
    db_path = _resolve_db_path(db_path_value, has_env_db_path, manifest_path)
    if not db_path.is_file():
        raise DatabaseLoadError(
            f"DuckDB catalog file not found at {db_path}. Set AIBOM_DB_PATH or update duckdb_file in manifest.json."
        )
    try:
        verified = _verify_checksum(db_path, db_sha)
    except OSError as exc:
        raise DatabaseLoadError(f"Could not read DuckDB catalog at {db_path}.") from exc
    if not verified:
        raise DatabaseLoadError(
            "Local DuckDB checksum mismatch. Verify AIBOM_DB_SHA256."
        )

    _LOGGER.info("Using DuckDB knowledge base at %s", db_path)
    return db_path, db_sha.lower()


def _resolve_db_path(
    db_path_value: str, is_env_override: bool, manifest_path: Optional[Path]
) -> Path:
    """Resolve local DB path relative to CWD or manifest location."""
    candidate = Path(db_path_value).expanduser()
    if candidate.is_absolute():
        return candidate
    if is_env_override:
        return (Path.cwd() / candidate).resolve()
    if manifest_path:
        return (manifest_path.parent / candidate).resolve()
    return (Path.cwd() / candidate).resolve()


def _verify_checksum(path: Path, expected_sha: str) -> bool:
    """Verify file checksum matches expected SHA-256."""
    digest = hashlib.sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    computed = digest.hexdigest()
    matches = computed.lower() == expected_sha.lower()
    if not matches:
        _LOGGER.error(
            "Checksum mismatch for %s; expected %s, got %s",
            path,
            expected_sha,
            computed,
        )
    return matches


def _load_manifest() -> Tuple[Optional[dict], Optional[Path]]:
    """Load an explicitly configured catalog override manifest."""
    env_manifest = os.environ.get("AIBOM_MANIFEST_PATH")
    if not env_manifest:
        return None, None

    path = Path(env_manifest).expanduser()
    if not path.exists():
        return None, None

    try:
        with open(path, "r", encoding="utf-8") as file_obj:
            contents = json.load(file_obj)
        return (contents if isinstance(contents, dict) else None), path
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("Failed to load manifest.json from %s: %s", path, exc)
        return None, path
