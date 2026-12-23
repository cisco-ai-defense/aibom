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

"""Tests for the manifest's ``sdk_versions`` and the early CLI version check."""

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


def _bundle(tmp_path: Path, *, kb_version: str = "2.1.0"):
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
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, manifest_path


def _manager() -> KBManager:
    return KBManager(manifest_url=_POINTER, installed_cli_version="2.0.0")


def _write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_manifest_model_accepts_sdk_versions(tmp_path):
    manifest, _ = _bundle(tmp_path)
    parsed = KBManifestV2.model_validate(manifest)
    assert parsed.sdk_versions == {"python": {"demo": ["1.0.0", "2.0.0"]}}

    del manifest["sdk_versions"]
    assert KBManifestV2.model_validate(manifest).sdk_versions == {}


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
    manifest, _ = _bundle(tmp_path)
    manifest["sdk_versions"] = sdk_versions
    with pytest.raises(ValidationError):
        KBManifestV2.model_validate(manifest)


def test_prefetched_install_accepts_a_manifest_with_sdk_versions(tmp_path):
    _, manifest_path = _bundle(tmp_path)
    user_root = tmp_path / "user"
    manager = _manager()
    with patch.object(manager, "_user_root", return_value=user_root):
        installed = manager.install_prefetched(manifest_path)
        assert installed == user_root / "catalogs" / "kb-2.1.0.duckdb"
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
