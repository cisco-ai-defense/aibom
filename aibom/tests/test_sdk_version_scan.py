# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for SDK-version-aware scans of a multi-version KB."""

from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest
from typer.testing import CliRunner

from aibom.cli import _scan_cache_settings, app
from aibom.models import AIComponent, AIComponentType, ScanContext, ScanResult
from aibom.models.enums import Severity
from aibom.models.scan import SourceResult
from aibom.reporters import get_reporter
from aibom.scan_pipeline import PipelineResult
from aibom.scanners.kb_enrichment_scanner import KBEnrichmentScanner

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


def _catalog(path: Path, rows: list[tuple[str, str]]) -> None:
    """Write ``(class name, sdk_version)`` agent rows of the ``demo_sdk`` SDK."""

    connection = duckdb.connect(str(path))
    try:
        connection.execute(_COMPONENT_TABLE)
        connection.execute(
            "CREATE TABLE sdk_catalog (framework VARCHAR, package_name VARCHAR, "
            "ecosystem VARCHAR, kind VARCHAR, sdk_version VARCHAR, language VARCHAR)"
        )
        for name, version in rows:
            connection.execute(
                "INSERT INTO component_catalog "
                "(id, label, concept, framework, sig_name, type, sdk_version) "
                "VALUES (?, ?, 'agent', 'demo_sdk', ?, 'class', ?)",
                [f"demo_sdk.agents.{name}", name, f"{name}.__init__", version],
            )
            connection.execute(
                "INSERT INTO sdk_catalog VALUES "
                "('demo_sdk', 'demo-sdk', 'pypi', 'sdk', ?, 'python')",
                [version],
            )
    finally:
        connection.close()


@pytest.fixture()
def split_kb(tmp_path: Path, monkeypatch) -> Path:
    """An installed KB whose older SDK version lives in the history file."""

    monkeypatch.delenv("AIBOM_MANIFEST_PATH", raising=False)
    kb_dir = tmp_path / "catalogs"
    kb_dir.mkdir()
    primary = kb_dir / "kb-2026.1.0.duckdb"
    _catalog(primary, [("Agent", "2.0.0"), ("Planner", "2.0.0")])
    _catalog(
        kb_dir / "kb-2026.1.0.history.duckdb",
        [("Agent", "1.0.0"), ("OldAgent", "1.0.0")],
    )
    return primary


def _scan(
    kb: Path, project: Path, requirements: str | None, pins: dict[str, str] | None
):
    project.mkdir(exist_ok=True)
    (project / "app.py").write_text(
        "from demo_sdk.agents import Agent, OldAgent, Planner\n"
        "a = Agent()\n"
        "b = OldAgent()\n"
        "c = Planner()\n",
        encoding="utf-8",
    )
    if requirements is not None:
        (project / "requirements.txt").write_text(requirements, encoding="utf-8")
    context = ScanContext(
        paths=[str(project)], kb_path=str(kb), sdk_version_pins=pins or {}
    )
    components, _ = KBEnrichmentScanner().scan(context)
    return {
        component.metadata["assigned_to"]: component
        for component in components
        if "assigned_to" in component.metadata
    }


def test_unpinned_scan_matches_the_newest_version_without_a_source(split_kb, tmp_path):
    found = _scan(split_kb, tmp_path / "project", "demo-sdk>=1\n", None)
    assert sorted(found) == ["a", "c"]
    for component in found.values():
        assert component.sdk_version is None
        assert component.metadata["kb_sdk_version"] == "2.0.0"
        assert "sdk_version_source" not in component.metadata


def test_requirements_pin_selects_the_history_version(split_kb, tmp_path):
    found = _scan(split_kb, tmp_path / "project", "demo-sdk==1.0.0\n", None)
    assert sorted(found) == ["a", "b"]
    for component in found.values():
        assert component.sdk_version == "1.0.0"
        assert component.metadata["sdk_version_source"] == "lockfile"
        assert component.metadata["kb_sdk_version"] == "1.0.0"


def test_pyproject_pin_is_reported_as_pyproject(split_kb, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "app"\ndependencies = ["demo-sdk==2.0.0"]\n',
        encoding="utf-8",
    )
    found = _scan(split_kb, project, None, None)
    assert sorted(found) == ["a", "c"]
    assert {c.metadata["sdk_version_source"] for c in found.values()} == {"pyproject"}


def test_cli_pin_overrides_the_detected_version(split_kb, tmp_path):
    found = _scan(
        split_kb, tmp_path / "project", "demo-sdk==2.0.0\n", {"demo-sdk": "1.0.0"}
    )
    assert sorted(found) == ["a", "b"]
    for component in found.values():
        assert component.sdk_version == "1.0.0"
        assert component.metadata["sdk_version_source"] == "pin"


def test_missing_version_falls_back_and_warns(split_kb, tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        found = _scan(split_kb, tmp_path / "project", "demo-sdk==1.5.0\n", None)
    assert sorted(found) == ["a", "b"]
    for component in found.values():
        assert component.sdk_version == "1.5.0"
        assert component.metadata["sdk_version_source"] == "fallback"
        assert component.metadata["kb_sdk_version"] == "1.0.0"
    assert (
        "Knowledge base 2026.1.0 has no demo_sdk 1.5.0 catalog" in caplog.text
    ), caplog.text
    assert "matching against demo_sdk 1.0.0 instead" in caplog.text


def test_scan_without_the_history_file_uses_the_primary_versions(split_kb, tmp_path):
    split_kb.with_name("kb-2026.1.0.history.duckdb").unlink()
    found = _scan(split_kb, tmp_path / "project", "demo-sdk==1.0.0\n", None)
    assert sorted(found) == ["a", "c"]
    for component in found.values():
        assert component.metadata["sdk_version_source"] == "fallback"
        assert component.metadata["kb_sdk_version"] == "2.0.0"


def test_unreadable_history_is_ignored_with_a_warning(split_kb, tmp_path, caplog):
    split_kb.with_name("kb-2026.1.0.history.duckdb").write_bytes(b"not duckdb")
    with caplog.at_level(logging.WARNING):
        found = _scan(split_kb, tmp_path / "project", None, None)
    assert sorted(found) == ["a", "c"]
    assert "Ignoring unreadable SDK catalog history" in caplog.text


def _component(**metadata) -> AIComponent:
    return AIComponent(
        name="agent",
        component_type=AIComponentType.AGENT,
        file_path="app.py",
        line_number=2,
        framework="demo_sdk",
        sdk_version="1.0.0",
        metadata=metadata,
    )


def _cyclonedx_properties(component: AIComponent) -> dict[str, str]:
    result = ScanResult(sources=[SourceResult(path="repo", components=[component])])
    buffer = StringIO()
    get_reporter("cyclonedx").render(result, buffer)
    document = json.loads(buffer.getvalue())
    (rendered,) = document["components"]
    return {item["name"]: item["value"] for item in rendered.get("properties", [])}


def test_cyclonedx_emits_sdk_version_and_source():
    properties = _cyclonedx_properties(
        _component(sdk_version_source="fallback", kb_sdk_version="0.9.0")
    )
    assert properties["cisco-aibom:sdk_version"] == "1.0.0"
    assert properties["cisco-aibom:sdk_version_source"] == "fallback"
    assert properties["cisco-aibom:kb_sdk_version"] == "0.9.0"


def test_cyclonedx_omits_absent_sdk_version_properties():
    component = _component()
    component.sdk_version = None
    properties = _cyclonedx_properties(component)
    assert not any("sdk_version" in name for name in properties)


def _empty_run(seen: dict):
    def fake_run(self):
        seen["sdk_version_pins"] = self.sdk_version_pins
        return PipelineResult(
            components=[],
            relationships=[],
            agentic_risk_flags=[],
            agentic_candidate_count=0,
            external_deps=[],
            timings=[],
            total_elapsed_s=0.0,
        )

    return fake_run


def _analyze(tmp_path: Path, *extra: str):
    source = tmp_path / "repo"
    source.mkdir(exist_ok=True)
    (source / "app.py").write_text("print('hello')\n", encoding="utf-8")
    seen: dict = {}
    with patch("aibom.cli.ensure_llm_runtime_available"):
        with patch("aibom.scan_cache.load_cached", return_value=None):
            with patch("aibom.scan_cache.save_cached"):
                with patch("aibom.scan_pipeline.ScanPipeline.run", _empty_run(seen)):
                    result = CliRunner().invoke(
                        app,
                        [
                            "analyze",
                            str(source),
                            "--output-format",
                            "json",
                            "--output-file",
                            str(tmp_path / "report.json"),
                            "--llm-model",
                            "test-model",
                            *extra,
                        ],
                    )
    return result, seen


def test_analyze_passes_parsed_pins_to_the_pipeline(tmp_path):
    result, seen = _analyze(
        tmp_path,
        "--sdk-version-pin",
        "Demo_SDK=1.0.0",
        "--sdk-version-pin",
        "other==2.1",
    )
    assert result.exit_code == 0, result.output
    assert seen["sdk_version_pins"] == {"demo-sdk": "1.0.0", "other": "2.1"}


def test_analyze_rejects_a_malformed_pin(tmp_path):
    result, seen = _analyze(tmp_path, "--sdk-version-pin", "demo-sdk")
    assert result.exit_code == 1
    output = " ".join(result.output.split())
    assert "--sdk-version-pin" in output
    assert "expected <package>=<version>" in output
    assert seen == {}


def _cache_settings(**pins):
    return _scan_cache_settings(
        strict=False,
        min_severity=Severity.INFO,
        llm_config=None,
        agentic_scope="all",
        agentic_batch_size=5,
        agentic_concurrency=1,
        agentic_fast_model=None,
        agentic_timeout=120,
        agentic_max_consecutive_failures=3,
        agentic_max_retry_seconds=1200,
        include_code_snippets=False,
        agentic_review_secrets=False,
        container_tier="auto",
        custom_catalog=None,
        atr_enrichment=False,
        **pins,
    )


def test_pins_namespace_the_scan_cache_key():
    unpinned = _cache_settings()
    assert "sdk_version_pins" not in unpinned
    assert _cache_settings(sdk_version_pins={}) == unpinned
    pinned = _cache_settings(sdk_version_pins={"b": "2", "a": "1"})
    assert pinned["sdk_version_pins"] == {"a": "1", "b": "2"}
