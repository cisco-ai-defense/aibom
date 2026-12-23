# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import ANY, MagicMock, patch

import pytest
from typer.testing import CliRunner

from aibom.cli import ANALYZER_VERSION, app
from aibom.db_loader import DatabaseLoadError, ScanCatalog
from aibom.scan_pipeline import PipelineResult

runner = CliRunner()


def test_analyze_requires_output_file_for_json():
    result = runner.invoke(app, ["analyze", "src", "--output-format", "json"])
    assert result.exit_code != 0


def test_analyze_rejects_invalid_output_format():
    result = runner.invoke(app, ["analyze", "src", "--output-format", "bad"])
    assert result.exit_code != 0
    assert "Invalid output format" in result.output


def test_analyze_rejects_legacy_ui_output_format():
    result = runner.invoke(app, ["analyze", "src", "--output-format", "ui"])
    assert result.exit_code != 0
    assert "Invalid output format" in result.output


@pytest.mark.parametrize(
    ("flags", "env", "refresh"),
    [
        ([], {}, True),
        (["--no-network"], {}, False),
        ([], {"AIBOM_NO_NETWORK": "1"}, False),
    ],
)
def test_analyze_refreshes_catalog_only_online(
    tmp_path, monkeypatch, flags, env, refresh
):
    monkeypatch.delenv("AIBOM_NO_NETWORK", raising=False)
    with (
        patch("aibom.cli.ensure_llm_runtime_available"),
        patch(
            "aibom.cli.resolve_scan_catalog", side_effect=DatabaseLoadError("test")
        ) as resolve,
    ):
        result = runner.invoke(
            app,
            [
                "analyze",
                str(tmp_path),
                "--llm-model",
                "test-model",
                "--output-file",
                str(tmp_path / "report.txt"),
                *flags,
            ],
            env=env,
        )

    assert "Could not load knowledge base" in result.output
    resolve.assert_called_once_with(refresh=refresh, resources=ANY)


def test_analyze_rejects_unverified_catalog_override_without_traceback(
    monkeypatch,
    tmp_path,
):
    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    (tmp_path / "candidate.duckdb").write_bytes(b"not the expected catalog")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "duckdb_file": "candidate.duckdb",
                "duckdb_sha256": "unused",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIBOM_MANIFEST_PATH", str(manifest))

    with patch("aibom.cli.ensure_llm_runtime_available"):
        result = runner.invoke(
            app,
            [
                "analyze",
                str(source_dir),
                "--llm-model",
                "not-used",
                "--output-file",
                str(tmp_path / "report.txt"),
            ],
        )

    assert result.exit_code == 1
    assert "Could not load knowledge base" in result.output
    assert "checksum mismatch" in result.output
    assert "Traceback" not in result.output


def test_kb_request_submits_one_package_with_schema_v2_contract():
    response = {
        "request": {
            "request_id": "00000000-0000-4000-8000-000000000001",
            "state": "queued",
            "disposition": "ready_in_build",
        },
        "coalesced": False,
        "quota_remaining": 9,
        "rate_limit": {"limit": "10", "remaining": "9", "reset": "1234"},
    }
    with patch(
        "aibom.cli.KBManager.request_build",
        return_value=response,
    ) as request_build:
        result = runner.invoke(
            app,
            [
                "kb",
                "request",
                "--ecosystem",
                "pypi",
                "--package",
                "example-sdk",
                "--symbol",
                "example_sdk.Client",
                "--api-key",
                "test-key",
                "--api-base",
                "https://api.example.com",
            ],
        )

    assert result.exit_code == 0
    request_build.assert_called_once_with(
        ecosystem="pypi",
        package_name="example-sdk",
        symbols=["example_sdk.Client"],
        api_key="test-key",
        api_base="https://api.example.com",
    )
    assert "ready_in_build" in result.output
    assert "Quota remaining: 9" in result.output


def test_kb_request_reads_grouped_coverage_gaps_as_one_bulk_request(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "aibom_analysis": {
                    "coverage_gaps": {
                        "packages": [
                            {
                                "ecosystem": "pypi",
                                "package_name": "example-sdk",
                                "symbols": ["example_sdk.Client"],
                            },
                            {
                                "ecosystem": "npm",
                                "package_name": "example-ai",
                                "symbols": ["ExampleAgent"],
                            },
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    response = {
        "request_ids": ["00000000-0000-4000-8000-000000000002"],
        "duplicates": [],
        "rejected": [],
        "quota_remaining": 8,
        "rate_limit": {},
    }
    with patch(
        "aibom.cli.KBManager.request_bulk",
        return_value=response,
    ) as request_bulk:
        result = runner.invoke(
            app,
            [
                "kb",
                "request",
                "--from-scan",
                str(report),
                "--api-key",
                "test-key",
                "--api-base",
                "https://api.example.com",
            ],
        )

    assert result.exit_code == 0
    requests = request_bulk.call_args.args[0]
    assert requests == [
        {
            "ecosystem": "npm",
            "package_name": "example-ai",
            "symbols": ["ExampleAgent"],
        },
        {
            "ecosystem": "pypi",
            "package_name": "example-sdk",
            "symbols": ["example_sdk.Client"],
        },
    ]


def test_analyze_defaults_cache_root_for_scan_and_agentic(tmp_path):
    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    (source_dir / "app.py").write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"
    shared_root = tmp_path / "shared-cache"
    seen: dict[str, object] = {}

    def fake_pipeline_run(self):
        seen["agentic_cache_dir"] = self.agentic_cache_dir
        return PipelineResult(
            components=[],
            relationships=[],
            agentic_risk_flags=[],
            agentic_candidate_count=0,
            external_deps=[],
            timings=[],
            total_elapsed_s=0.0,
        )

    with patch("aibom.cli.ensure_llm_runtime_available"):
        with patch("aibom.cli.resolve_cache_root", return_value=shared_root):
            with patch("aibom.scan_cache.load_cached", return_value=None) as mock_load:
                with patch("aibom.scan_cache.save_cached") as mock_save:
                    with patch(
                        "aibom.scan_pipeline.ScanPipeline.run", fake_pipeline_run
                    ):
                        result = runner.invoke(
                            app,
                            [
                                "analyze",
                                str(source_dir),
                                "--output-format",
                                "json",
                                "--output-file",
                                str(report),
                                "--llm-model",
                                "test-model",
                            ],
                        )

    assert result.exit_code == 0
    assert mock_load.call_args.args[0] == shared_root / "scan"
    assert mock_save.call_args.args[0] == shared_root / "scan"
    assert seen["agentic_cache_dir"] == shared_root / "agentic"


def test_analyze_reports_the_selected_catalog_identity(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"
    catalog = ScanCatalog(
        path=tmp_path / "kb-2.1.0.duckdb",
        kb_version="2.1.0",
        schema_version=2,
        build_type="floor",
    )
    seen = []

    def fake_pipeline_run(self):
        seen.append(self.kb_path)
        return PipelineResult(
            components=[],
            relationships=[],
            agentic_risk_flags=[],
            agentic_candidate_count=0,
            external_deps=[],
            timings=[],
            total_elapsed_s=0.0,
        )

    with (
        patch("aibom.cli.ensure_llm_runtime_available"),
        patch("aibom.cli.resolve_cache_root", return_value=tmp_path / "cache"),
        patch("aibom.cli.resolve_scan_catalog", return_value=catalog),
        patch("aibom.scan_pipeline.ScanPipeline.run", fake_pipeline_run),
    ):
        result = runner.invoke(
            app,
            [
                "analyze",
                str(source),
                "--output-format",
                "json",
                "--output-file",
                str(report),
                "--llm-model",
                "test-model",
            ],
        )

    assert result.exit_code == 0, result.output
    assert seen == [str(catalog.path)]
    payload = json.loads(report.read_text(encoding="utf-8"))
    metadata = payload["aibom_analysis"]["metadata"]
    assert metadata["kb_version"] == "2.1.0"
    assert metadata["schema_version"] == 2
    assert metadata["build_type"] == "floor"
    assert metadata["cli_version"] == ANALYZER_VERSION


@pytest.mark.parametrize("use_org_cache", [False, True], ids=["scan", "org"])
def test_analyze_reuses_scan_results_only_for_the_same_catalog(tmp_path, use_org_cache):
    from aibom.incremental import OrgCache
    from aibom.models import ScanResult

    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("print('hello')\n", encoding="utf-8")
    options = []
    expected_hit = "Cache hit"
    org_cache = OrgCache(base_dir=tmp_path / "org")
    if use_org_cache:
        (source / ".git").mkdir()
        options.append("--skip-unchanged")
        expected_hit = "Org cache hit"

    original = ScanCatalog(
        path=tmp_path / "original.duckdb",
        kb_version="2.4.0",
        schema_version=2,
        build_type="floor",
        sha256="a" * 64,
    )
    updated = ScanCatalog(
        path=tmp_path / "updated.duckdb",
        kb_version="2.5.0",
        schema_version=2,
        build_type="floor",
        sha256=original.sha256,
    )
    rebuilt = ScanCatalog(
        path=tmp_path / "rebuilt.duckdb",
        kb_version=updated.kb_version,
        schema_version=2,
        build_type="floor",
        sha256="b" * 64,
    )
    catalogs = [original, updated, rebuilt, rebuilt, None, None]
    scan_result = PipelineResult(
        components=[],
        relationships=[],
        agentic_risk_flags=[],
        agentic_candidate_count=0,
        external_deps=[],
        timings=[],
        total_elapsed_s=0.0,
    )

    with (
        patch("aibom.cli.ensure_llm_runtime_available"),
        patch("aibom.cli.resolve_scan_catalog", side_effect=catalogs),
        patch("aibom.incremental.OrgCache", return_value=org_cache),
        patch.object(org_cache, "_get_head_sha", return_value="unchanged"),
        patch("aibom.scan_pipeline.ScanPipeline.run", return_value=scan_result) as run,
    ):
        if use_org_cache:
            org_cache.store(str(source.resolve()), ScanResult())
        for index, (catalog, expected_scans) in enumerate(
            zip(catalogs, [1, 2, 3, 3, 4, 4], strict=True)
        ):
            report = tmp_path / f"report-{index}.json"
            result = runner.invoke(
                app,
                [
                    "analyze",
                    str(source),
                    "--output-format",
                    "json",
                    "--output-file",
                    str(report),
                    "--llm-model",
                    "test-model",
                    "--cache-dir",
                    str(tmp_path / "cache"),
                    *options,
                ],
            )
            assert result.exit_code == 0, result.output
            assert run.call_count == expected_scans
            assert (expected_hit in result.output) == (index in {3, 5})
            metadata = json.loads(report.read_text(encoding="utf-8"))["aibom_analysis"][
                "metadata"
            ]
            assert metadata["kb_version"] == (catalog.kb_version if catalog else "")


def test_analyze_component_summary_flag_adds_key_to_json_report(tmp_path):
    from aibom.models import AIComponent, AIComponentType

    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    (source_dir / "app.py").write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"

    detected = [
        AIComponent(
            name="router_agent",
            component_type=AIComponentType.AGENT,
            file_path=str(source_dir / "app.py"),
            line_number=12,
        ),
        AIComponent(
            name="calc_tool",
            component_type=AIComponentType.TOOL,
            file_path=str(source_dir / "app.py"),
            line_number=25,
        ),
    ]

    def fake_pipeline_run(self):
        return PipelineResult(
            components=list(detected),
            relationships=[],
            agentic_risk_flags=[],
            agentic_candidate_count=0,
            external_deps=[],
            timings=[],
            total_elapsed_s=0.0,
        )

    with patch("aibom.cli.ensure_llm_runtime_available"):
        with patch("aibom.scan_cache.load_cached", return_value=None):
            with patch("aibom.scan_cache.save_cached"):
                with patch("aibom.scan_pipeline.ScanPipeline.run", fake_pipeline_run):
                    result = runner.invoke(
                        app,
                        [
                            "analyze",
                            str(source_dir),
                            "--output-format",
                            "json",
                            "--output-file",
                            str(report),
                            "--component-summary",
                            "--llm-model",
                            "test-model",
                        ],
                    )

    assert result.exit_code == 0, result.output
    data = json.loads(report.read_text())
    analysis = data["aibom_analysis"]
    assert "component_summary" in analysis
    source_summaries = analysis["component_summary"]
    assert len(source_summaries) == 1
    entries = next(iter(source_summaries.values()))
    assert entries == [
        {
            "component_type": "agent",
            "name": "router_agent",
            "file_path": str(source_dir / "app.py"),
            "line_number": 12,
        },
        {
            "component_type": "tool",
            "name": "calc_tool",
            "file_path": str(source_dir / "app.py"),
            "line_number": 25,
        },
    ]


def test_analyze_without_component_summary_flag_omits_key(tmp_path):
    from aibom.models import AIComponent, AIComponentType

    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    (source_dir / "app.py").write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"

    def fake_pipeline_run(self):
        return PipelineResult(
            components=[
                AIComponent(
                    name="router_agent",
                    component_type=AIComponentType.AGENT,
                    file_path=str(source_dir / "app.py"),
                    line_number=12,
                )
            ],
            relationships=[],
            agentic_risk_flags=[],
            agentic_candidate_count=0,
            external_deps=[],
            timings=[],
            total_elapsed_s=0.0,
        )

    with patch("aibom.cli.ensure_llm_runtime_available"):
        with patch("aibom.scan_cache.load_cached", return_value=None):
            with patch("aibom.scan_cache.save_cached"):
                with patch("aibom.scan_pipeline.ScanPipeline.run", fake_pipeline_run):
                    result = runner.invoke(
                        app,
                        [
                            "analyze",
                            str(source_dir),
                            "--output-format",
                            "json",
                            "--output-file",
                            str(report),
                            "--llm-model",
                            "test-model",
                        ],
                    )

    assert result.exit_code == 0, result.output
    data = json.loads(report.read_text())
    assert "component_summary" not in data["aibom_analysis"]


@patch("aibom.cli.ensure_llm_runtime_available", return_value=None)
@patch("aibom.multi_repo.is_git_url", return_value=True)
@patch("aibom.multi_repo.ClonedRepo")
def test_analyze_records_clone_failures_in_json_output(
    mock_cloned_repo, _mock_is_git_url, _mock_preflight, tmp_path
):
    report = tmp_path / "report.json"
    mock_cloned_repo.return_value.__enter__.side_effect = RuntimeError("network down")

    result = runner.invoke(
        app,
        [
            "analyze",
            "https://github.com/acme/bad-repo.git",
            "--output-format",
            "json",
            "--output-file",
            str(report),
            "--llm-model",
            "test-model",
            "--llm-api-base",
            "http://localhost:11434",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(report.read_text())
    analysis = data["aibom_analysis"]
    assert analysis["metadata"]["error_count"] == 1
    assert analysis["metadata"]["sources_analyzed"] == 1
    assert analysis["metadata"]["sources_with_errors"] == 1
    assert analysis["metadata"]["status"] == "failed"
    assert analysis["errors"] == ["Clone failed: network down"]


def test_analyze_scan_cache_hit_finalizes_per_source_status(tmp_path):
    """Regression: a scan_cache hit must mark the per-source ``summary.status``
    as a terminal value (``completed``).

    Previously the cache-hit branch in ``aibom.cli.analyze`` ``continue``-d
    out of the scan loop without updating ``source_summary``, so the source
    landed in the report with ``status="in_progress"`` even though the run
    overall had ``status="completed"``. That violates the producer contract
    that every per-source status must be terminal at submission time.
    """
    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    (source_dir / "app.py").write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"
    cached_payload = {
        "_v2": True,
        "components": [],
        "relationships": [],
        "_agentic_risk_flags": [],
        "_agentic_candidate_count": 0,
    }
    telemetry = MagicMock(enabled=True)

    def _explode(self):
        raise AssertionError(
            "scan_cache hit must short-circuit ScanPipeline.run; pipeline ran"
        )

    with patch(
        "aibom.agentic_telemetry.create_agentic_telemetry",
        return_value=telemetry,
    ):
        with patch("aibom.cli.ensure_llm_runtime_available"):
            with patch("aibom.scan_cache.load_cached", return_value=cached_payload):
                with patch("aibom.scan_cache.save_cached"):
                    with patch("aibom.scan_pipeline.ScanPipeline.run", _explode):
                        result = runner.invoke(
                            app,
                            [
                                "analyze",
                                str(source_dir),
                                "--output-format",
                                "json",
                                "--output-file",
                                str(report),
                                "--llm-model",
                                "test-model",
                            ],
                        )

    assert result.exit_code == 0, result.output
    data = json.loads(report.read_text(encoding="utf-8"))
    sources = data["aibom_analysis"]["sources"]
    assert sources, "expected at least one source in report"
    terminal = {"completed", "completed_with_errors", "failed", "skipped"}
    for src_key, src in sources.items():
        status = src["summary"]["status"]
        assert status in terminal, (
            f"source {src_key!r} status={status!r} is not terminal "
            "after scan_cache hit"
        )
        assert (
            status == "completed"
        ), f"expected completed after scan_cache hit, got {status!r}"
        assert src["summary"][
            "last_generated_at"
        ], f"source {src_key!r} missing last_generated_at after cache hit"
    summary = telemetry.record_summary.call_args.kwargs
    assert summary["status"] == "cache_hit"
    assert summary["candidate_count"] == 0
    assert summary["candidate_count_available"] is False
    assert summary["final_component_count"] == 0


def test_analyze_pipeline_exception_emits_failed_source_summary(tmp_path):
    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    (source_dir / "app.py").write_text("print('hello')\n", encoding="utf-8")
    report = tmp_path / "report.json"
    telemetry = MagicMock(enabled=True)

    with patch(
        "aibom.agentic_telemetry.create_agentic_telemetry",
        return_value=telemetry,
    ):
        with patch("aibom.cli.ensure_llm_runtime_available"):
            with patch("aibom.scan_cache.load_cached", return_value=None):
                with patch("aibom.scan_cache.save_cached"):
                    with patch(
                        "aibom.scan_pipeline.ScanPipeline.run",
                        side_effect=RuntimeError("scanner failed"),
                    ):
                        result = runner.invoke(
                            app,
                            [
                                "analyze",
                                str(source_dir),
                                "--output-format",
                                "json",
                                "--output-file",
                                str(report),
                                "--llm-model",
                                "test-model",
                            ],
                        )

    assert result.exit_code != 0
    telemetry.record_summary.assert_called_once_with(
        source_id=str(source_dir),
        source_kind="directory",
        status="failed",
    )
    telemetry.drain.assert_called_once_with(timeout_s=2.0)


def test_analyze_unexpected_source_discovery_failure_emits_one_summary(tmp_path):
    source_dir = tmp_path / "repo"
    source_dir.mkdir()
    report = tmp_path / "report.json"
    telemetry = MagicMock(enabled=True)

    with patch(
        "aibom.agentic_telemetry.create_agentic_telemetry",
        return_value=telemetry,
    ):
        with patch("aibom.cli.ensure_llm_runtime_available"):
            with patch(
                "aibom.multi_repo.is_git_url",
                side_effect=OSError("source discovery failed"),
            ):
                result = runner.invoke(
                    app,
                    [
                        "analyze",
                        str(source_dir),
                        "--output-format",
                        "json",
                        "--output-file",
                        str(report),
                        "--llm-model",
                        "test-model",
                    ],
                )

    assert result.exit_code != 0
    telemetry.record_summary.assert_called_once_with(
        source_id=str(source_dir),
        source_kind="unknown",
        status="failed",
    )
    telemetry.drain.assert_called_once_with(timeout_s=2.0)
