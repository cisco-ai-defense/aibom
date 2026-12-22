# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for SDK-version-aware lookups against multi-version catalogs."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from aibom.catalog_db import CatalogDB, history_path_for

_COMPONENT_TABLE = """
CREATE TABLE component_catalog (
    id VARCHAR NOT NULL,
    label VARCHAR NOT NULL,
    concept VARCHAR NOT NULL,
    subconcept VARCHAR,
    framework VARCHAR NOT NULL,
    sig_name VARCHAR,
    "type" VARCHAR NOT NULL,
    parent_id VARCHAR,
    language VARCHAR NOT NULL DEFAULT 'python',
    sdk_version VARCHAR NOT NULL,
    is_public BOOLEAN NOT NULL DEFAULT TRUE,
    deprecated BOOLEAN NOT NULL DEFAULT FALSE,
    deprecated_since VARCHAR,
    aliases VARCHAR,
    PRIMARY KEY (id, sdk_version)
)
"""
_SDK_TABLE = """
CREATE TABLE sdk_catalog (
    framework VARCHAR NOT NULL,
    package_name VARCHAR NOT NULL,
    ecosystem VARCHAR NOT NULL,
    kind VARCHAR NOT NULL,
    sdk_version VARCHAR NOT NULL,
    language VARCHAR NOT NULL,
    PRIMARY KEY (framework, sdk_version)
)
"""


def _catalog(path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    """Write a schema-v2 style catalog of ``(id, concept, framework, version)``."""

    connection = duckdb.connect(str(path))
    try:
        connection.execute(_COMPONENT_TABLE)
        connection.execute(_SDK_TABLE)
        for entry_id, concept, framework, version in rows:
            connection.execute(
                "INSERT INTO component_catalog "
                "(id, label, concept, framework, sig_name, type, sdk_version) "
                "VALUES (?, ?, ?, ?, ?, 'class', ?)",
                [
                    entry_id,
                    entry_id.rsplit(".", 1)[-1],
                    concept,
                    framework,
                    None,
                    version,
                ],
            )
            connection.execute(
                "INSERT OR IGNORE INTO sdk_catalog VALUES (?, ?, 'pypi', 'sdk', ?, "
                "'python')",
                [framework, framework.replace("_", "-").upper(), version],
            )
        connection.execute(
            "CREATE TABLE component_catalog_last_seg AS "
            "SELECT id, sdk_version, split_part(id, '.', -1) AS last_seg "
            "FROM component_catalog"
        )
    finally:
        connection.close()
    return path


@pytest.fixture()
def multi_version_kb(tmp_path: Path) -> Path:
    return _catalog(
        tmp_path / "kb-1.0.duckdb",
        [
            ("demo_sdk.Agent", "agent", "demo_sdk", "1.0.0"),
            ("demo_sdk.Agent", "agent", "demo_sdk", "1.10.0"),
            ("demo_sdk.LegacyTool", "tool", "demo_sdk", "1.0.0"),
            ("demo_sdk.NewTool", "tool", "demo_sdk", "1.10.0"),
            ("other_sdk.Model", "model", "other_sdk", "0.2"),
        ],
    )


def _ids(db: CatalogDB, suffixes: list[str]) -> list[tuple[str, str]]:
    return sorted(
        (row["id"], row["sdk_version"])
        for row in db.find_components_by_suffixes(suffixes)
    )


def test_defaults_to_the_newest_version_of_each_framework(multi_version_kb):
    with CatalogDB(multi_version_kb) as db:
        assert db.versioned is True
        assert db.available_sdk_versions() == {
            "demo_sdk": ["1.0.0", "1.10.0"],
            "other_sdk": ["0.2"],
        }
        assert db.selected_sdk_versions() == {
            "demo_sdk": "1.10.0",
            "other_sdk": "0.2",
        }
        assert _ids(db, ["Agent", "LegacyTool", "NewTool", "Model"]) == [
            ("demo_sdk.Agent", "1.10.0"),
            ("demo_sdk.NewTool", "1.10.0"),
            ("other_sdk.Model", "0.2"),
        ]
        assert _ids(db, ["demo_sdk.LegacyTool"]) == []


def test_selecting_a_version_rebuilds_the_lookup_index(multi_version_kb):
    with CatalogDB(multi_version_kb) as db:
        assert _ids(db, ["LegacyTool"]) == []
        db.select_sdk_versions({"demo_sdk": "1.0.0"})
        assert db.selected_sdk_versions()["demo_sdk"] == "1.0.0"
        assert db.selected_sdk_versions()["other_sdk"] == "0.2"
        assert _ids(db, ["Agent", "LegacyTool", "NewTool"]) == [
            ("demo_sdk.Agent", "1.0.0"),
            ("demo_sdk.LegacyTool", "1.0.0"),
        ]
        assert db.find_ids_by_path_and_concept("demo_sdk", ["tool"]) == [
            "demo_sdk.LegacyTool"
        ]


def test_rejects_a_version_the_kb_does_not_carry(multi_version_kb):
    with CatalogDB(multi_version_kb) as db:
        with pytest.raises(ValueError, match="no demo_sdk 9.9 catalog"):
            db.select_sdk_versions({"demo_sdk": "9.9"})
        with pytest.raises(ValueError, match="no absent 1.0 catalog"):
            db.select_sdk_versions({"absent": "1.0"})


def test_history_versions_join_the_primary_catalog(tmp_path):
    primary = _catalog(
        tmp_path / "kb-2.0.duckdb",
        [("demo_sdk.Agent", "agent", "demo_sdk", "2.0.0")],
    )
    history = _catalog(
        tmp_path / "kb-2.0.history.duckdb",
        [
            ("demo_sdk.Agent", "agent", "demo_sdk", "1.0.0"),
            ("demo_sdk.OldAgent", "agent", "demo_sdk", "1.0.0"),
        ],
    )
    assert history_path_for(primary) == history
    with CatalogDB(primary, history_path=history) as db:
        assert db.available_sdk_versions() == {"demo_sdk": ["1.0.0", "2.0.0"]}
        assert _ids(db, ["Agent", "OldAgent"]) == [("demo_sdk.Agent", "2.0.0")]
        db.select_sdk_versions({"demo_sdk": "1.0.0"})
        assert _ids(db, ["Agent", "OldAgent"]) == [
            ("demo_sdk.Agent", "1.0.0"),
            ("demo_sdk.OldAgent", "1.0.0"),
        ]
        assert db.sdk_package_frameworks() == {"demo-sdk": {"demo_sdk"}}


def test_history_path_for_requires_an_installed_sibling(tmp_path):
    primary = _catalog(tmp_path / "kb-3.0.duckdb", [])
    assert history_path_for(primary) is None
    assert history_path_for(tmp_path / "kb-3.0.history.duckdb") is None
    assert history_path_for(tmp_path / "catalog.db") is None


def test_unversioned_history_is_rejected_and_the_connection_closed(tmp_path):
    primary = _catalog(
        tmp_path / "kb-4.0.duckdb",
        [("demo_sdk.Agent", "agent", "demo_sdk", "2.0.0")],
    )
    history = tmp_path / "kb-4.0.history.duckdb"
    connection = duckdb.connect(str(history))
    connection.execute("CREATE TABLE component_catalog (id VARCHAR)")
    connection.close()
    with pytest.raises(ValueError, match="no versioned component_catalog"):
        CatalogDB(primary, history_path=history)
    with pytest.raises(FileNotFoundError, match="SDK catalog history not found"):
        CatalogDB(primary, history_path=tmp_path / "missing.duckdb")
    # The history file is not held open after the failed attach.
    duckdb.connect(str(history)).close()


def test_legacy_catalog_without_sdk_versions_is_unchanged(tmp_path):
    path = tmp_path / "legacy.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute(
        "CREATE TABLE component_catalog (id TEXT PRIMARY KEY, label TEXT, "
        "concept TEXT, framework TEXT, sig_name TEXT, type TEXT, "
        "catalog_label TEXT)"
    )
    connection.execute(
        "INSERT INTO component_catalog VALUES "
        "('pkg.Agent', 'Agent', 'agent', 'pkg', 'Agent', 'class', 'Agent')"
    )
    connection.close()
    with CatalogDB(path) as db:
        assert db.versioned is False
        assert db.available_sdk_versions() == {}
        assert db.sdk_package_frameworks() == {}
        db.select_sdk_versions({})
        with pytest.raises(ValueError, match="no SDK versions"):
            db.select_sdk_versions({"pkg": "1.0"})
        rows = db.find_components_by_suffixes(["Agent"])
    assert [row["id"] for row in rows] == ["pkg.Agent"]
    assert "sdk_version" not in rows[0]
