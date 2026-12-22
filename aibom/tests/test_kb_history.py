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

"""Tests for the SDK catalog history artifact and the early CLI version check."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import duckdb
import httpx
import pytest
import respx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import ValidationError

from aibom.kb.manager import KBError, KBManager
from aibom.kb.manifest import KBManifestV2

_S3_ORIGIN = "https://example-public.s3.us-west-2.amazonaws.com"
_POINTER = f"{_S3_ORIGIN}/aibom/kb/manifest.json"


def _gzip_catalog(directory: Path, name: str, versions: list[str]) -> Path:
    db_path = directory / f"{name}.duckdb"
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(
            "CREATE TABLE component_catalog (id VARCHAR, framework VARCHAR, "
            "sdk_version VARCHAR)"
        )
        for version in versions:
            connection.execute(
                "INSERT INTO component_catalog VALUES ('demo.Agent', 'demo', ?)",
                [version],
            )
    finally:
        connection.close()
    artifact = directory / f"{name}.duckdb.gz"
    with db_path.open("rb") as source, gzip.open(artifact, "wb") as output:
        output.write(source.read())
    db_path.unlink()
    return artifact


def _sign(private_key: ec.EllipticCurvePrivateKey, artifact: Path) -> Path:
    signature = private_key.sign(artifact.read_bytes(), ec.ECDSA(hashes.SHA256()))
    path = artifact.with_name(artifact.name + ".sig")
    path.write_bytes(base64.b64encode(signature) + b"\n")
    return path


def _bundle(tmp_path: Path, *, kb_version: str = "2.1.0", history: bool = True):
    """Write a signed schema-v2 manifest and its objects under their S3 names."""

    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True)
    private_key = ec.generate_private_key(ec.SECP256R1())
    artifact = _gzip_catalog(bundle, "aibom_catalog", ["2.0.0"])
    _sign(private_key, artifact)
    (bundle / "cosign.pub").write_bytes(
        private_key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    prefix = f"{_S3_ORIGIN}/aibom/kb/schema-v2/v{kb_version}"
    manifest = {
        "artifact_state": "authoritative",
        "authoritative": True,
        "schema_version": 2,
        "vocabulary_version": "2.0.0",
        "min_cli_version": "2.0.0",
        "kb_version": kb_version,
        "build_type": "floor",
        "generated_at": "2026-08-01T00:00:00Z",
        "duckdb": {
            "url": f"{prefix}/aibom_catalog.duckdb.gz",
            "size_bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        },
        "signature": {
            "algorithm": "ECDSA_SHA_256",
            "url": f"{prefix}/aibom_catalog.duckdb.gz.sig",
            "public_key_url": f"{prefix}/cosign.pub",
            "key_id": "test-signing-key",
        },
        "freshness_api": "https://api.example.com/api/v1/aibom/kb/packages/freshness",
        "has_enrichment": True,
        "contents": {"component_catalog": {"rows": 1}},
        "provenance": {
            "source_commit": "test-source",
            "pipeline_version": "test-pipeline",
            "config_version": "test-config",
            "model_version": "test-model",
            "tools_version": "test-tools",
            "input_fingerprint": "test-fingerprint",
        },
        "source_candidate": {
            "build_id": "test-build",
            "validation_report_url": f"{prefix}/validation-report.json",
        },
        "sdk_versions": {"python": {"demo": ["1.0.0", "2.0.0"]}},
    }
    if history:
        older = _gzip_catalog(bundle, "sdk_catalog_history", ["1.0.0"])
        _sign(private_key, older)
        manifest["sdk_catalog_history"] = {
            "url": f"{prefix}/sdk_catalog_history.duckdb.gz",
            "size_bytes": older.stat().st_size,
            "sha256": hashlib.sha256(older.read_bytes()).hexdigest(),
            "signature_url": f"{prefix}/sdk_catalog_history.duckdb.gz.sig",
        }
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, manifest_path


def _manager() -> KBManager:
    return KBManager(manifest_url=_POINTER, installed_cli_version="2.0.0")


def _write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_manifest_model_accepts_sdk_versions_and_history(tmp_path):
    manifest, _ = _bundle(tmp_path)
    parsed = KBManifestV2.model_validate(manifest)
    assert parsed.sdk_versions == {"python": {"demo": ["1.0.0", "2.0.0"]}}
    assert parsed.sdk_catalog_history is not None
    assert parsed.sdk_catalog_history.url.endswith("/sdk_catalog_history.duckdb.gz")

    del manifest["sdk_versions"], manifest["sdk_catalog_history"]
    parsed = KBManifestV2.model_validate(manifest)
    assert parsed.sdk_versions == {}
    assert parsed.sdk_catalog_history is None


@pytest.mark.parametrize(
    "sdk_versions",
    [
        {"": {"demo": ["1.0"]}},
        {"python": {"": ["1.0"]}},
        {"python": {"demo": []}},
        {"python": {"demo": ["1.0", "1.0"]}},
        {"python": {"demo": [" "]}},
        {"python": {"demo": "1.0"}},
    ],
)
def test_manifest_model_rejects_malformed_sdk_versions(tmp_path, sdk_versions):
    manifest, _ = _bundle(tmp_path, history=False)
    manifest["sdk_versions"] = sdk_versions
    with pytest.raises(ValidationError):
        KBManifestV2.model_validate(manifest)


def test_manifest_model_rejects_malformed_history(tmp_path):
    manifest, _ = _bundle(tmp_path)
    manifest["sdk_catalog_history"]["sha256"] = "ABC"
    with pytest.raises(ValidationError):
        KBManifestV2.model_validate(manifest)
    manifest, _ = _bundle(tmp_path / "second")
    manifest["sdk_catalog_history"]["extra"] = True
    with pytest.raises(ValidationError):
        KBManifestV2.model_validate(manifest)


def test_prefetched_install_verifies_and_installs_the_history(tmp_path):
    _, manifest_path = _bundle(tmp_path)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        installed = manager.install_prefetched(manifest_path)
        history = manager.history_duckdb_path("2.1.0")
        assert installed == user_root / "catalogs" / "kb-2.1.0.duckdb"
        assert history == user_root / "catalogs" / "kb-2.1.0.history.duckdb"
        assert history.exists()
        assert (user_root / "catalogs" / "kb-2.1.0.history.duckdb.gz").exists()
        assert (user_root / "catalogs" / "kb-2.1.0.history.duckdb.gz.sig").exists()
        assert not list((user_root / "catalogs").glob("*.part"))
        assert manager.verify() is True
        info = manager.info()
    assert info["history_path"] == str(history.resolve())
    assert info["history_entity_count"] == 1
    connection = duckdb.connect(str(history), read_only=True)
    try:
        assert connection.execute(
            "SELECT sdk_version FROM component_catalog"
        ).fetchall() == [("1.0.0",)]
    finally:
        connection.close()


def test_history_checksum_mismatch_installs_nothing(tmp_path):
    manifest, manifest_path = _bundle(tmp_path)
    manifest["sdk_catalog_history"]["sha256"] = "0" * 64
    _write_manifest(manifest_path, manifest)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        with pytest.raises(KBError, match="checksum mismatch for SDK catalog history"):
            manager.install_prefetched(manifest_path)
    catalogs = user_root / "catalogs"
    assert sorted(p.name for p in catalogs.iterdir()) == []
    assert not (user_root / "manifest.json").exists()


def test_history_signature_must_verify(tmp_path):
    _, manifest_path = _bundle(tmp_path)
    signature = manifest_path.parent / "sdk_catalog_history.duckdb.gz.sig"
    signature.write_bytes(
        (manifest_path.parent / "aibom_catalog.duckdb.gz.sig").read_bytes()
    )
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        with pytest.raises(KBError, match="signature verification failed"):
            manager.install_prefetched(manifest_path)
    assert not (user_root / "manifest.json").exists()


def test_missing_prefetched_history_is_an_error(tmp_path):
    _, manifest_path = _bundle(tmp_path)
    (manifest_path.parent / "sdk_catalog_history.duckdb.gz").unlink()
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=tmp_path / "user"):
        with pytest.raises(KBError, match="Failed to read prefetched KB objects"):
            manager.install_prefetched(manifest_path)


def test_history_size_must_match_the_manifest(tmp_path):
    manifest, manifest_path = _bundle(tmp_path)
    manifest["sdk_catalog_history"]["size_bytes"] += 1
    _write_manifest(manifest_path, manifest)
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=tmp_path / "user"):
        with pytest.raises(KBError, match="SDK catalog history size"):
            manager.install_prefetched(manifest_path)


def test_reinstalling_without_history_removes_the_old_history(tmp_path):
    _, with_history = _bundle(tmp_path / "a")
    _, without_history = _bundle(tmp_path / "b", history=False)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        manager.install_prefetched(with_history)
        assert manager.history_duckdb_path("2.1.0").exists()
        manager.install_prefetched(without_history)
        assert not manager.history_duckdb_path("2.1.0").exists()
        assert not list((user_root / "catalogs").glob("*.history.*"))
        assert manager.verify() is True
        assert "history_path" not in manager.info()


def test_verify_fails_when_the_installed_history_changes(tmp_path):
    _, manifest_path = _bundle(tmp_path)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        manager.install_prefetched(manifest_path)
        compressed = user_root / "catalogs" / "kb-2.1.0.history.duckdb.gz"
        compressed.write_bytes(compressed.read_bytes() + b"x")
        assert manager.verify() is False
        manager.install_prefetched(manifest_path)
        assert manager.verify() is True
        manager.history_duckdb_path("2.1.0").unlink()
        assert manager.verify() is False
        with pytest.raises(KBError, match="Local SDK catalog history missing"):
            manager.info()


def _mock_bundle_routes(manifest: dict, bundle: Path) -> dict[str, respx.Route]:
    routes = {}
    urls = {
        manifest["duckdb"]["url"]: "aibom_catalog.duckdb.gz",
        manifest["signature"]["url"]: "aibom_catalog.duckdb.gz.sig",
        manifest["signature"]["public_key_url"]: "cosign.pub",
    }
    history = manifest.get("sdk_catalog_history")
    if history:
        urls[history["url"]] = "sdk_catalog_history.duckdb.gz"
        urls[history["signature_url"]] = "sdk_catalog_history.duckdb.gz.sig"
    for url, name in urls.items():
        routes[name] = respx.get(url).mock(
            return_value=httpx.Response(200, content=(bundle / name).read_bytes())
        )
    return routes


@respx.mock
def test_download_fetches_and_verifies_the_history(tmp_path):
    manifest, manifest_path = _bundle(tmp_path)
    respx.get(_POINTER).mock(return_value=httpx.Response(200, json=manifest))
    routes = _mock_bundle_routes(manifest, manifest_path.parent)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        installed = manager.download()
        assert installed.exists()
        assert manager.history_duckdb_path("2.1.0").exists()
        assert manager.verify() is True
    assert routes["sdk_catalog_history.duckdb.gz"].called
    assert routes["sdk_catalog_history.duckdb.gz.sig"].called


@respx.mock
def test_download_rejects_a_history_outside_the_version_prefix(tmp_path):
    manifest, manifest_path = _bundle(tmp_path)
    manifest["sdk_catalog_history"][
        "url"
    ] = f"{_S3_ORIGIN}/aibom/kb/schema-v2/v9.9.9/sdk_catalog_history.duckdb.gz"
    respx.get(_POINTER).mock(return_value=httpx.Response(200, json=manifest))
    routes = _mock_bundle_routes(manifest, manifest_path.parent)
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=tmp_path / "user"):
        with pytest.raises(KBError, match="sdk_catalog_history.url"):
            manager.download()
    assert not any(route.called for route in routes.values())


@respx.mock
def test_download_rejects_a_history_with_the_wrong_signature_url(tmp_path):
    manifest, _ = _bundle(tmp_path)
    manifest["sdk_catalog_history"]["signature_url"] = manifest["signature"]["url"]
    respx.get(_POINTER).mock(return_value=httpx.Response(200, json=manifest))
    manager = _manager()
    with pytest.raises(KBError, match="sdk_catalog_history.signature_url"):
        manager.download()


@respx.mock
def test_failed_history_download_keeps_the_last_good_install(tmp_path):
    manifest, manifest_path = _bundle(tmp_path)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        manager.install_prefetched(manifest_path)
        saved = (user_root / "manifest.json").read_text(encoding="utf-8")
        respx.get(_POINTER).mock(return_value=httpx.Response(200, json=manifest))
        routes = _mock_bundle_routes(manifest, manifest_path.parent)
        routes["sdk_catalog_history.duckdb.gz"].mock(
            return_value=httpx.Response(200, content=b"truncated")
        )
        with pytest.raises(KBError, match="SDK catalog history size"):
            manager.download()
        assert (user_root / "manifest.json").read_text(encoding="utf-8") == saved
        assert not list((user_root / "catalogs").glob("*.part"))
        assert manager.verify() is True


class TestMinCliVersionBeforeStrictValidation:
    """A newer manifest may carry fields this CLI does not know yet."""

    def _future_manifest(self, tmp_path: Path, min_cli_version: str):
        manifest, manifest_path = _bundle(tmp_path)
        manifest["min_cli_version"] = min_cli_version
        manifest["field_from_a_newer_cli"] = {"anything": True}
        _write_manifest(manifest_path, manifest)
        return manifest, manifest_path

    @respx.mock
    def test_download_reports_the_upgrade_not_the_unknown_field(self, tmp_path):
        manifest, _ = self._future_manifest(tmp_path, "2.3.0")
        respx.get(_POINTER).mock(return_value=httpx.Response(200, json=manifest))
        with pytest.raises(KBError, match="installed 2.0.0, required 2.3.0") as exc:
            _manager().download()
        assert "pip install --upgrade cisco-aibom" in str(exc.value)
        assert "extra_forbidden" not in str(exc.value)

    @respx.mock
    def test_check_reports_the_upgrade(self, tmp_path):
        manifest, _ = self._future_manifest(tmp_path, "2.3.0")
        respx.get(_POINTER).mock(return_value=httpx.Response(200, json=manifest))
        manager = _manager()
        with patch.object(manager, "_user_root", return_value=tmp_path / "user"):
            with pytest.raises(KBError, match="required 2.3.0"):
                manager.check()

    def test_prefetched_install_reports_the_upgrade(self, tmp_path):
        _, manifest_path = self._future_manifest(tmp_path, "2.3.0")
        with pytest.raises(KBError, match="required 2.3.0"):
            _manager().install_prefetched(manifest_path)

    def test_supported_cli_still_rejects_unknown_fields(self, tmp_path):
        _, manifest_path = self._future_manifest(tmp_path, "2.0.0")
        with pytest.raises(KBError, match="extra_forbidden"):
            _manager().install_prefetched(manifest_path)

    def test_malformed_min_cli_version_is_reported_by_validation(self, tmp_path):
        manifest, manifest_path = _bundle(tmp_path)
        manifest["min_cli_version"] = "not-a-version"
        _write_manifest(manifest_path, manifest)
        with pytest.raises(KBError, match="Invalid prefetched manifest") as exc:
            _manager().install_prefetched(manifest_path)
        assert "min_cli_version" in str(exc.value)
