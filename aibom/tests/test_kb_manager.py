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

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import httpx
import pytest
import respx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from aibom.kb.manager import (
    CATALOG_CHECK_INTERVAL_SECONDS,
    DEFAULT_MANIFEST_URL,
    KBError,
    KBManager,
)
from aibom.kb.manifest import KBManifest, KBManifestIndex

HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"

_S3_ORIGIN = "https://example-public.s3.us-west-2.amazonaws.com"


def _schema_v2_bundle(
    tmp_path, *, kb_version="2.0.0", min_cli_version="2.0.0", row=1, signer=None
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "source.duckdb"
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute("""CREATE TABLE component_catalog (
               id INTEGER, label VARCHAR, concept VARCHAR, framework VARCHAR,
               sig_name VARCHAR, "type" VARCHAR
            )""")
        connection.execute(
            "INSERT INTO component_catalog VALUES (?, 'class', 'agent', 'test', NULL, 'class')",
            [row],
        )
    finally:
        connection.close()

    artifact = tmp_path / "aibom_catalog.duckdb.gz"
    with db_path.open("rb") as source, gzip.open(artifact, "wb") as output:
        output.write(source.read())

    private_key = signer or ec.generate_private_key(ec.SECP256R1())
    signature = private_key.sign(artifact.read_bytes(), ec.ECDSA(hashes.SHA256()))
    signature_path = tmp_path / "aibom_catalog.duckdb.gz.sig"
    signature_path.write_bytes(base64.b64encode(signature) + b"\n")
    public_key_path = tmp_path / "cosign.pub"
    public_key_path.write_bytes(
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
        "min_cli_version": min_cli_version,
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
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, manifest_path, artifact, signature_path, public_key_path


@pytest.fixture
def release_signer():
    return ec.generate_private_key(ec.SECP256R1())


def _signed_pointer(
    bundle, signer, *, published_at="2026-08-02T00:00:00Z", installed_duckdb=None
):
    manifest, manifest_path, *_ = bundle
    version_url = (
        f"{_S3_ORIGIN}/aibom/kb/schema-v2/v{manifest['kb_version']}/manifest.json"
    )
    manifest_bytes = manifest_path.read_bytes()
    respx.get(version_url).respond(content=manifest_bytes)
    database = manifest_path.with_name("source.duckdb").read_bytes()
    signed = {
        "type": "aibom-kb-release-metadata/v1",
        "schema_version": manifest["schema_version"],
        "artifact_state": manifest["artifact_state"],
        "kb_version": manifest["kb_version"],
        "build_type": manifest["build_type"],
        "vocabulary_version": manifest["vocabulary_version"],
        "min_cli_version": manifest["min_cli_version"],
        "generated_at": manifest["generated_at"],
        "published_at": published_at,
        "duckdb": manifest["duckdb"],
        "installed_duckdb": {
            "size_bytes": len(database),
            "sha256": hashlib.sha256(database).hexdigest(),
        },
        "version_manifest": {
            "url": version_url,
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        },
        "key_id": manifest["signature"]["key_id"],
    }
    if installed_duckdb is not None:
        signed["installed_duckdb"] = installed_duckdb
    payload = json.dumps(signed, separators=(",", ":")).encode("utf-8")
    return {
        **manifest,
        "release": {
            "payload": base64.b64encode(payload).decode("ascii"),
            "algorithm": "ECDSA_SHA_256",
            "key_id": signed["key_id"],
            "signature": base64.b64encode(
                signer.sign(payload, ec.ECDSA(hashes.SHA256()))
            ).decode("ascii"),
        },
    }


def _mock_version_release(pointer):
    release_url = pointer["duckdb"]["url"].rsplit("/", 1)[0] + "/release.json"
    return respx.get(release_url).respond(json=pointer["release"])


@pytest.fixture
def v2_manager(tmp_path, monkeypatch):
    manager = KBManager(
        manifest_url=f"{_S3_ORIGIN}/aibom/kb/manifest.json",
        installed_cli_version="2.0.0",
    )
    monkeypatch.setattr(manager, "_user_root", lambda: tmp_path / "user")
    monkeypatch.setattr(
        manager, "_config_path", lambda: tmp_path / "config" / "kb.json"
    )
    return manager


def _mock_v2_objects(bundle):
    manifest, _, artifact, signature, public_key = bundle
    return (
        respx.get(manifest["duckdb"]["url"]).mock(
            return_value=httpx.Response(
                200,
                content=artifact.read_bytes(),
                headers={"Content-Type": "application/gzip"},
            )
        ),
        respx.get(manifest["signature"]["url"]).mock(
            return_value=httpx.Response(200, content=signature.read_bytes())
        ),
        respx.get(manifest["signature"]["public_key_url"]).mock(
            return_value=httpx.Response(200, content=public_key.read_bytes())
        ),
    )


def test_kb_manifest_model_creation_and_serialization():
    m = KBManifest(
        kb_version="1.0.0",
        min_cli_version="0.5.0",
        duckdb_sha256="abc",
        duckdb_url="https://example.com/kb.duckdb",
        size_bytes=100,
        entity_count=42,
        created_at="2026-01-01T00:00:00Z",
        sdk_versions={"python": "3.12"},
    )
    dumped = m.model_dump()
    assert dumped["kb_version"] == "1.0.0"
    assert dumped["duckdb_sha256"] == "abc"
    roundtrip = KBManifest.model_validate(dumped)
    assert roundtrip.model_dump_json() == m.model_dump_json()

    older = KBManifest(
        kb_version="0.9.0",
        duckdb_sha256="def",
        duckdb_url="https://example.com/old.duckdb",
    )
    idx = KBManifestIndex(latest=m, versions=[older])
    raw = json.loads(idx.model_dump_json())
    restored = KBManifestIndex.model_validate(raw)
    assert restored.latest.kb_version == "1.0.0"
    assert len(restored.versions) == 1
    assert restored.versions[0].kb_version == "0.9.0"


def test_kb_manager_compute_sha256(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"hello")
    mgr = KBManager()
    assert mgr._compute_sha256(p) == HELLO_SHA256


def test_kb_manager_verify_true_when_checksum_matches(tmp_path):
    root = tmp_path
    catalogs = root / "catalogs"
    catalogs.mkdir(parents=True)
    db_path = catalogs / "kb-1.0.0.duckdb"
    db_path.write_bytes(b"kb-data")
    sha = hashlib.sha256(b"kb-data").hexdigest()
    manifest = {
        "kb_version": "1.0.0",
        "duckdb_sha256": sha,
        "duckdb_url": "https://example.com/k.duckdb",
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    mgr = KBManager()
    with (
        patch.object(mgr, "_user_root", return_value=root),
        patch.object(mgr, "_local_manifest_path", return_value=root / "manifest.json"),
        patch.object(mgr, "_kb_duckdb_path", return_value=db_path),
    ):
        assert mgr.verify() is True


def test_kb_manager_verify_false_when_checksum_mismatches(tmp_path):
    root = tmp_path
    catalogs = root / "catalogs"
    catalogs.mkdir(parents=True)
    db_path = catalogs / "kb-1.0.0.duckdb"
    db_path.write_bytes(b"wrong")
    manifest = {
        "kb_version": "1.0.0",
        "duckdb_sha256": hashlib.sha256(b"kb-data").hexdigest(),
        "duckdb_url": "https://example.com/k.duckdb",
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    mgr = KBManager()
    with (
        patch.object(mgr, "_user_root", return_value=root),
        patch.object(mgr, "_local_manifest_path", return_value=root / "manifest.json"),
        patch.object(mgr, "_kb_duckdb_path", return_value=db_path),
    ):
        assert mgr.verify() is False


def test_kb_manager_info_returns_expected_keys(tmp_path):
    root = tmp_path
    catalogs = root / "catalogs"
    catalogs.mkdir(parents=True)
    db_path = catalogs / "kb-2.1.0.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE TABLE component_catalog (id INTEGER)")
        con.execute("INSERT INTO component_catalog VALUES (1), (2), (3)")
    finally:
        con.close()

    manifest = {
        "kb_version": "2.1.0",
        "duckdb_sha256": "unused",
        "duckdb_url": "https://example.com/k.duckdb",
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    mgr = KBManager()
    with (
        patch.object(mgr, "_user_root", return_value=root),
        patch.object(mgr, "_local_manifest_path", return_value=root / "manifest.json"),
        patch.object(mgr, "_kb_duckdb_path", return_value=db_path),
    ):
        info = mgr.info()

    assert set(info.keys()) == {
        "version",
        "path",
        "sha256",
        "size_bytes",
        "entity_count",
        "last_modified",
    }
    assert info["version"] == "2.1.0"
    assert info["entity_count"] == 3
    assert info["path"] == str(db_path.resolve())
    assert info["sha256"] == hashlib.sha256(db_path.read_bytes()).hexdigest()
    assert info["size_bytes"] == db_path.stat().st_size


def test_kb_manager_info_surfaces_schema_v2_candidate_offline(tmp_path):
    root = tmp_path
    db_path = root / "aibom_catalog.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE TABLE component_catalog (id INTEGER)")
        con.execute("INSERT INTO component_catalog VALUES (1)")
    finally:
        con.close()

    manifest = {
        "artifact_state": "candidate",
        "authoritative": False,
        "schema_version": 2,
        "build_id": "candidate-2026-07-24",
        "min_cli_version": "2.0.0",
        "vocabulary_version": "v2.0",
        "duckdb": {
            "filename": db_path.name,
            "size_bytes": db_path.stat().st_size,
            "sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    mgr = KBManager()
    with patch.object(
        mgr,
        "_local_manifest_path",
        return_value=root / "manifest.json",
    ):
        info = mgr.info()

    assert info["version"] == "candidate-2026-07-24"
    assert info["path"] == str(db_path.resolve())
    assert info["schema_version"] == 2
    assert info["vocabulary_version"] == "v2.0"
    assert info["concept_count"] == 20
    assert "document_loader" in info["concepts"]


@respx.mock
def test_kb_manager_check_update_available_when_remote_newer(tmp_path):
    root = tmp_path
    manifest_url = "https://check.test/manifest.json"
    local = KBManifest(
        kb_version="1.0.0",
        duckdb_sha256="a",
        duckdb_url="https://x/k.duckdb",
    )
    (root / "manifest.json").write_text(
        local.model_dump_json(),
        encoding="utf-8",
    )
    remote_index = {
        "latest": {
            "kb_version": "2.0.0",
            "duckdb_sha256": "b",
            "duckdb_url": "https://x/new.duckdb",
        },
        "versions": [],
    }
    respx.get(manifest_url).mock(return_value=httpx.Response(200, json=remote_index))
    mgr = KBManager(manifest_url=manifest_url, installed_cli_version="1.10.1")
    with patch.object(mgr, "_user_root", return_value=root):
        out = mgr.check()
    assert out["update_available"] is True
    assert out["current_version"] == "1.0.0"
    assert out["latest_version"] == "2.0.0"
    assert out["download_url"] == "https://x/new.duckdb"


@respx.mock
def test_kb_manager_check_no_update_when_same_version(tmp_path):
    root = tmp_path
    manifest_url = "https://check.test/manifest.json"
    local = KBManifest(
        kb_version="2.0.0",
        duckdb_sha256="a",
        duckdb_url="https://x/k.duckdb",
    )
    (root / "manifest.json").write_text(
        local.model_dump_json(),
        encoding="utf-8",
    )
    remote_index = {
        "latest": {
            "kb_version": "2.0.0",
            "duckdb_sha256": "b",
            "duckdb_url": "https://x/k.duckdb",
        },
        "versions": [],
    }
    respx.get(manifest_url).mock(return_value=httpx.Response(200, json=remote_index))
    mgr = KBManager(manifest_url=manifest_url, installed_cli_version="1.10.1")
    with patch.object(mgr, "_user_root", return_value=root):
        out = mgr.check()
    assert out["update_available"] is False
    assert out["current_version"] == "2.0.0"
    assert out["latest_version"] == "2.0.0"


@respx.mock
def test_kb_manager_download_writes_db_manifest_and_verifies_checksum(tmp_path):
    root = tmp_path
    body = b"duckdb-payload"
    sha = hashlib.sha256(body).hexdigest()
    manifest_url = "https://kb.test/manifest.json"
    duck_url = "https://kb.test/file.duckdb"
    index = {
        "latest": {
            "kb_version": "3.4.5",
            "duckdb_sha256": sha,
            "duckdb_url": duck_url,
            "size_bytes": 0,
        },
        "versions": [],
    }
    respx.get(manifest_url).mock(return_value=httpx.Response(200, json=index))
    respx.get(duck_url).mock(return_value=httpx.Response(200, content=body))

    mgr = KBManager(manifest_url=manifest_url, installed_cli_version="1.10.1")
    with patch.object(mgr, "_user_root", return_value=root):
        dest = mgr.download()

    assert dest == root / "catalogs" / "kb-3.4.5.duckdb"
    assert dest.read_bytes() == body
    mp = root / "manifest.json"
    saved = KBManifest.model_validate_json(mp.read_text(encoding="utf-8"))
    assert saved.kb_version == "3.4.5"
    assert saved.duckdb_sha256.lower() == sha.lower()


@respx.mock
def test_v2_download_cannot_fall_back_to_legacy_index(v2_manager):
    respx.get(v2_manager._resolve_manifest_url(None)).respond(
        json={"latest": {"duckdb_url": "https://example.test/legacy.duckdb"}}
    )
    with pytest.raises(KBError, match="requires a schema-v2 KB manifest"):
        v2_manager.download()


def test_schema_v2_prefetched_install_verifies_signature_and_cache(tmp_path):
    _, manifest_path, artifact, signature, public_key = _schema_v2_bundle(tmp_path)
    user_root = tmp_path / "user"
    manager = KBManager(
        manifest_url=f"{_S3_ORIGIN}/aibom/kb/manifest.json",
        installed_cli_version="2.0.0",
    )
    with patch.object(manager, "_user_root", return_value=user_root):
        installed = manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            signature_path=signature,
            public_key_path=public_key,
        )
        assert installed.exists()
        assert manager.verify() is True
        saved = json.loads((user_root / "manifest.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == 2
    assert saved["build_type"] == "floor"


def test_schema_v2_rejects_tampered_signature_and_preserves_last_good(tmp_path):
    _, manifest_path, artifact, signature, public_key = _schema_v2_bundle(tmp_path)
    user_root = tmp_path / "user"
    manager = KBManager(
        manifest_url=f"{_S3_ORIGIN}/aibom/kb/manifest.json",
        installed_cli_version="2.0.0",
    )
    with patch.object(manager, "_user_root", return_value=user_root):
        installed = manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            signature_path=signature,
            public_key_path=public_key,
        )
        before = installed.read_bytes()
        signature.write_bytes(base64.b64encode(b"not-a-valid-signature"))
        with pytest.raises(KBError, match="signature verification failed"):
            manager.install_prefetched(
                manifest_path,
                artifact_path=artifact,
                signature_path=signature,
                public_key_path=public_key,
            )
        assert installed.read_bytes() == before
        assert manager.verify() is True


@respx.mock
def test_schema_v2_rejects_min_cli_version_before_artifact_download(
    tmp_path, release_signer
):
    bundle = _schema_v2_bundle(tmp_path, min_cli_version="2.1.0", signer=release_signer)
    artifact_route, *_ = _mock_v2_objects(bundle)
    manifest_url = f"{_S3_ORIGIN}/aibom/kb/manifest.json"
    respx.get(manifest_url).respond(json=_signed_pointer(bundle, release_signer))
    manager = KBManager(manifest_url=manifest_url, installed_cli_version="2.0.0")
    with patch.object(manager, "_user_root", return_value=tmp_path / "user"):
        with pytest.raises(KBError, match="installed 2.0.0, required 2.1.0"):
            manager.download()
    assert artifact_route.called is False


@respx.mock
def test_schema_v2_rejects_non_s3_object_url_before_download(tmp_path, release_signer):
    bundle = _schema_v2_bundle(tmp_path, signer=release_signer)
    manifest, manifest_path, *_ = bundle
    manifest["duckdb"]["url"] = "https://downloads.example.com/aibom_catalog.duckdb.gz"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    artifact_route, *_ = _mock_v2_objects(bundle)
    manifest_url = f"{_S3_ORIGIN}/aibom/kb/manifest.json"
    respx.get(manifest_url).respond(json=_signed_pointer(bundle, release_signer))
    manager = KBManager(manifest_url=manifest_url, installed_cli_version="2.0.0")
    with pytest.raises(KBError, match="direct regional S3 HTTPS URL"):
        manager.download()
    assert not artifact_route.called


@respx.mock
@pytest.mark.parametrize(
    ("invalid", "error"),
    [
        ("missing", "requires valid signed release metadata"),
        ("signature", "Catalog release metadata verification failed"),
        ("version-manifest", "Versioned KB manifest checksum"),
        ("publication-time", "requires valid signed release metadata"),
    ],
)
def test_public_pointer_requires_a_verified_release_before_downloading_catalog(
    tmp_path, v2_manager, release_signer, invalid, error
):
    bundle = _schema_v2_bundle(tmp_path, signer=release_signer)
    pointer = _signed_pointer(
        bundle,
        release_signer,
        published_at=(
            "2026-08-02" if invalid == "publication-time" else "2026-08-02T00:00:00Z"
        ),
    )
    version_url = (
        f"{_S3_ORIGIN}/aibom/kb/schema-v2/v{bundle[0]['kb_version']}/manifest.json"
    )
    if invalid == "missing":
        pointer.pop("release")
    elif invalid == "signature":
        pointer["release"]["signature"] = base64.b64encode(b"invalid").decode("ascii")
    elif invalid == "version-manifest":
        respx.get(version_url).respond(content=b"{}")
    respx.get(v2_manager._default_manifest_url).respond(json=pointer)
    archive, *_ = _mock_v2_objects(bundle)

    with pytest.raises(KBError, match=error):
        v2_manager.download()
    assert not archive.called
    assert v2_manager.resolve_v2_catalog() is None


def test_schema_v2_manifest_rejects_unknown_fields(tmp_path):
    manifest, manifest_path, artifact, signature, public_key = _schema_v2_bundle(
        tmp_path
    )
    manifest["unexpected"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manager = KBManager(
        manifest_url=f"{_S3_ORIGIN}/aibom/kb/manifest.json",
        installed_cli_version="2.0.0",
    )
    with pytest.raises(KBError, match="extra_forbidden"):
        manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            signature_path=signature,
            public_key_path=public_key,
        )


def test_schema_v2_manifest_rejects_coerced_field_types(tmp_path):
    manifest, manifest_path, artifact, signature, public_key = _schema_v2_bundle(
        tmp_path
    )
    manifest["schema_version"] = "2"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manager = KBManager(
        manifest_url=f"{_S3_ORIGIN}/aibom/kb/manifest.json",
        installed_cli_version="2.0.0",
    )
    with pytest.raises(KBError, match="valid integer"):
        manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            signature_path=signature,
            public_key_path=public_key,
        )


def test_manifest_selection_precedence_is_explicit_then_pin_then_pointer(tmp_path):
    pointer = f"{_S3_ORIGIN}/aibom/kb/manifest.json"
    manager = KBManager(manifest_url=pointer, installed_cli_version="2.0.0")
    config_path = tmp_path / "kb.json"
    explicit_url = f"{_S3_ORIGIN}/aibom/kb/schema-v2/v2.8.0/manifest.json"
    with patch.object(manager, "_config_path", return_value=config_path):
        manager.set_pin("2.4.0")
        assert manager._selected_manifest_url(version=None, url=None) == (
            f"{_S3_ORIGIN}/aibom/kb/schema-v2/v2.4.0/manifest.json"
        )
        assert manager._selected_manifest_url(version="2.6.0", url=None) == (
            f"{_S3_ORIGIN}/aibom/kb/schema-v2/v2.6.0/manifest.json"
        )
        assert manager._selected_manifest_url(version=None, url=explicit_url) == (
            explicit_url
        )


def test_unsigned_rehearsal_requires_explicit_override(tmp_path):
    manifest, manifest_path, artifact, _, _ = _schema_v2_bundle(tmp_path)
    manifest["artifact_state"] = "rehearsal"
    manifest["authoritative"] = False
    manifest["signature"]["algorithm"] = "disabled"
    manifest["signature"]["public_key_url"] = ""
    manifest["signature"]["key_id"] = "disabled"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    user_root = tmp_path / "user"
    manager = KBManager(
        manifest_url=f"{_S3_ORIGIN}/aibom/kb/manifest.json",
        installed_cli_version="2.0.0",
    )
    with patch.object(manager, "_user_root", return_value=user_root):
        with pytest.raises(KBError, match="Unsigned KB artifacts are disabled"):
            manager.install_prefetched(manifest_path, artifact_path=artifact)
        installed = manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            allow_unsigned=True,
        )
    assert installed.exists()


def test_schema_v2_rejects_checksum_mismatch(tmp_path, v2_manager):
    manifest, manifest_path, artifact, signature, public_key = _schema_v2_bundle(
        tmp_path
    )
    manifest["duckdb"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(KBError, match="checksum mismatch"):
        v2_manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            signature_path=signature,
            public_key_path=public_key,
        )


def test_schema_v2_rejects_wrong_public_key(tmp_path, v2_manager):
    _, manifest_path, artifact, signature, public_key = _schema_v2_bundle(tmp_path)
    wrong_key = ec.generate_private_key(ec.SECP256R1()).public_key()
    public_key.write_bytes(
        wrong_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    with pytest.raises(KBError, match="signature verification failed"):
        v2_manager.install_prefetched(
            manifest_path,
            artifact_path=artifact,
            signature_path=signature,
            public_key_path=public_key,
        )


@respx.mock
def test_v2_catalog_selection_does_not_redownload_or_rehash_archive(
    tmp_path, v2_manager, release_signer
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    pointer = respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(bundle, release_signer)
    )
    objects = _mock_v2_objects(bundle)
    assert v2_manager.resolve_v2_catalog() is None
    assert not pointer.called
    installed = v2_manager.download()
    with patch.object(v2_manager, "_verify_cached_v2") as verify:
        assert v2_manager.resolve_v2_catalog()[0] == installed
        verify.assert_not_called()
    assert pointer.call_count == 1
    assert all(route.call_count == 1 for route in objects)


@pytest.mark.parametrize(
    ("older_install", "error"),
    [
        (False, "SHA-256 checksum mismatch for installed KB"),
        (True, "Extracted KB does not match the compressed artifact"),
    ],
)
def test_v2_catalog_selection_rejects_modified_duckdb(
    tmp_path, v2_manager, older_install, error
):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    replacement = _schema_v2_bundle(tmp_path / "replacement", row=2)
    installed = v2_manager.install_prefetched(bundle[1])
    if older_install:
        manifest_path = v2_manager._local_manifest_path()
        manifest = json.loads(manifest_path.read_bytes())
        manifest["_local_install"].pop("installed_duckdb", None)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert v2_manager.resolve_v2_catalog()[0] == installed

    contents = gzip.decompress(replacement[2].read_bytes())
    assert len(contents) == installed.stat().st_size
    installed.write_bytes(contents)

    with pytest.raises(KBError, match=error):
        v2_manager.resolve_v2_catalog()


@respx.mock
def test_analyze_catalog_checks_again_after_24_hours_without_redownloading(
    tmp_path, v2_manager, monkeypatch, release_signer
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    archive, _, public_key = _mock_v2_objects(bundle)
    pointer = respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(bundle, release_signer)
    )

    installed, _ = v2_manager.resolve_v2_catalog(refresh=True)
    next_invocation = KBManager(
        manifest_url=v2_manager._default_manifest_url, installed_cli_version="2.0.0"
    )
    monkeypatch.setattr(next_invocation, "_user_root", v2_manager._user_root)
    monkeypatch.setattr(next_invocation, "_config_path", v2_manager._config_path)
    assert next_invocation.resolve_v2_catalog(refresh=True)[0] == installed
    assert pointer.call_count == 1

    path = v2_manager._user_root() / "catalog-check.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["checked_at"] = time.time() - CATALOG_CHECK_INTERVAL_SECONDS
    path.write_text(json.dumps(record), encoding="utf-8")

    assert next_invocation.resolve_v2_catalog(refresh=True)[0] == installed
    assert next_invocation.resolve_v2_catalog(refresh=True)[0] == installed
    assert pointer.call_count == 2
    assert public_key.call_count == 2
    assert archive.call_count == 1
    assert list(installed.parent.parent.iterdir()) == [installed.parent]


@respx.mock
def test_analyze_catalog_downloads_on_first_use_then_refreshes_changed_release(
    tmp_path, v2_manager, release_signer
):
    original = _schema_v2_bundle(tmp_path / "first", signer=release_signer)
    updated = _schema_v2_bundle(
        tmp_path / "second", kb_version="2.1.0", row=2, signer=release_signer
    )
    pointer = respx.get(v2_manager._default_manifest_url).mock(
        side_effect=[
            httpx.Response(200, json=_signed_pointer(original, release_signer)),
            httpx.Response(
                200,
                json=_signed_pointer(
                    updated, release_signer, published_at="2026-08-03T00:00:00Z"
                ),
            ),
        ]
    )
    initial_objects = _mock_v2_objects(original)
    updated_objects = _mock_v2_objects(updated)

    initial_path, initial_manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert initial_manifest.kb_version == "2.0.0"
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == initial_path
    path = v2_manager._user_root() / "catalog-check.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["checked_at"] = time.time() - CATALOG_CHECK_INTERVAL_SECONDS
    path.write_text(json.dumps(record), encoding="utf-8")

    updated_path, updated_manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert updated_path != initial_path
    assert updated_manifest.kb_version == "2.1.0"
    with duckdb.connect(str(updated_path), read_only=True) as catalog:
        assert catalog.execute("SELECT id FROM component_catalog").fetchone() == (2,)
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == updated_path
    assert pointer.call_count == 2
    assert all(route.call_count == 1 for route in (*initial_objects, *updated_objects))


@respx.mock
@pytest.mark.parametrize(
    "remove_directory", [False, True], ids=["database", "directory"]
)
def test_online_analyze_reinstalls_missing_active_release(
    tmp_path, v2_manager, release_signer, remove_directory
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    pointer = respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(bundle, release_signer)
    )
    archive, *_ = _mock_v2_objects(bundle)
    installed, _ = v2_manager.resolve_v2_catalog(refresh=True)
    if remove_directory:
        shutil.rmtree(installed.parent)
    else:
        installed.unlink()

    with pytest.raises(KBError, match="kb download"):
        v2_manager.resolve_v2_catalog()
    assert pointer.call_count == 1

    recovered, manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert recovered == installed
    assert recovered.is_file()
    assert manifest.kb_version == bundle[0]["kb_version"]
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == recovered
    assert pointer.call_count == archive.call_count == 2


@respx.mock
def test_analyze_recovers_missing_latest_without_accepting_older_publication(
    tmp_path, v2_manager, release_signer
):
    current = _schema_v2_bundle(
        tmp_path / "current", kb_version="2.1.0", signer=release_signer
    )
    older = _schema_v2_bundle(tmp_path / "older", signer=release_signer)
    updated = _schema_v2_bundle(
        tmp_path / "updated", kb_version="2.2.0", signer=release_signer
    )
    pointer = respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(current, release_signer)
    )
    _mock_v2_objects(current)
    installed, _ = v2_manager.resolve_v2_catalog(refresh=True)
    local_manifest = v2_manager._local_manifest_path()
    previous_manifest = local_manifest.read_bytes()
    installed.unlink()

    pointer.respond(
        json=_signed_pointer(older, release_signer, published_at="2026-08-01T00:00:00Z")
    )
    older_archive, *_ = _mock_v2_objects(older)
    with pytest.raises(KBError, match="older than the accepted publication"):
        v2_manager.resolve_v2_catalog(refresh=True)
    assert not older_archive.called
    assert local_manifest.read_bytes() == previous_manifest

    pointer.respond(
        json=_signed_pointer(
            updated, release_signer, published_at="2026-08-03T00:00:00Z"
        )
    )
    _mock_v2_objects(updated)
    recovered, manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert recovered.is_file()
    assert manifest.kb_version == "2.2.0"
    assert v2_manager.verify()


@respx.mock
def test_analyze_reinstalls_missing_pin_without_changing_publication_history(
    tmp_path, v2_manager, release_signer
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    published = _signed_pointer(bundle, release_signer)
    pointer = respx.get(v2_manager._default_manifest_url).respond(json=published)
    version_release = _mock_version_release(published)
    archive, *_ = _mock_v2_objects(bundle)
    installed, _ = v2_manager.resolve_v2_catalog(refresh=True)
    accepted = v2_manager._accepted_public_releases()
    v2_manager.set_pin(bundle[0]["kb_version"])
    installed.unlink()

    with pytest.raises(KBError, match="kb download"):
        v2_manager.resolve_v2_catalog()
    recovered, manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert recovered.is_file()
    assert recovered == installed
    assert manifest.kb_version == v2_manager.configured_pin()
    assert v2_manager._accepted_public_releases() == accepted
    assert pointer.call_count == 1
    assert version_release.call_count == 1
    assert archive.call_count == 2


@respx.mock
def test_analyze_catalog_keeps_previous_install_and_retries_after_failed_check(
    tmp_path, v2_manager, release_signer
):
    original = _schema_v2_bundle(tmp_path / "first")
    updated = _schema_v2_bundle(tmp_path / "second", row=2, signer=release_signer)
    installed = v2_manager.install_prefetched(original[1])
    published = _signed_pointer(updated, release_signer)
    pointer = respx.get(v2_manager._default_manifest_url).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, json=published),
            httpx.Response(200, json=published),
        ]
    )
    _, signature, _ = _mock_v2_objects(updated)
    signature.mock(
        side_effect=[
            httpx.Response(200, content=original[3].read_bytes()),
            httpx.Response(200, content=updated[3].read_bytes()),
        ]
    )

    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == installed
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == installed
    assert not (v2_manager._user_root() / "catalog-check.json").exists()
    assert list(installed.parent.parent.iterdir()) == [installed.parent]

    updated_path, manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert updated_path == installed
    assert manifest.kb_version == original[0]["kb_version"]
    assert manifest.duckdb.sha256 == updated[0]["duckdb"]["sha256"]
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == updated_path
    assert pointer.call_count == 3


@respx.mock
def test_v2_rejects_old_publications_but_accepts_republished_rollback(
    tmp_path, v2_manager, release_signer, monkeypatch
):
    latest = _schema_v2_bundle(
        tmp_path / "latest", kb_version="2.2.0", signer=release_signer
    )
    older = _schema_v2_bundle(
        tmp_path / "older", kb_version="2.0.0", signer=release_signer
    )
    rollback = _schema_v2_bundle(
        tmp_path / "rollback", kb_version="2.0.0-r1", signer=release_signer
    )
    old_pointer = _signed_pointer(
        older, release_signer, published_at="2026-08-01T00:00:00Z"
    )
    version_release = _mock_version_release(old_pointer)
    respx.get(v2_manager._default_manifest_url).mock(
        side_effect=[
            httpx.Response(200, json=_signed_pointer(latest, release_signer)),
            httpx.Response(200, json=old_pointer),
            httpx.Response(200, json=old_pointer),
            httpx.Response(200, json=_signed_pointer(older, release_signer)),
            httpx.Response(
                200,
                json=_signed_pointer(
                    rollback, release_signer, published_at="2026-08-03T00:00:00Z"
                ),
            ),
        ]
    )
    _mock_v2_objects(latest)
    old_archive, *_ = _mock_v2_objects(older)
    _mock_v2_objects(rollback)

    original_path = v2_manager.download()
    with pytest.raises(KBError, match="older than the accepted publication"):
        v2_manager.check()
    assert v2_manager.resolve_v2_catalog()[0] == original_path
    assert not old_archive.called

    v2_manager.set_pin("2.0.0")
    pinned_path = v2_manager.download()
    assert v2_manager.resolve_v2_catalog()[0] == pinned_path
    assert version_release.call_count == 1
    v2_manager.set_pin(None)
    next_invocation = KBManager(
        manifest_url=v2_manager._default_manifest_url, installed_cli_version="2.0.0"
    )
    monkeypatch.setattr(next_invocation, "_user_root", v2_manager._user_root)
    monkeypatch.setattr(next_invocation, "_config_path", v2_manager._config_path)
    with pytest.raises(KBError, match="older than the accepted publication"):
        next_invocation.download()
    with pytest.raises(KBError, match="already has that published_at"):
        next_invocation.download()
    assert old_archive.call_count == 1
    assert next_invocation.resolve_v2_catalog()[0] == pinned_path

    next_invocation.download()
    assert next_invocation.resolve_v2_catalog()[1].kb_version == "2.0.0-r1"


@respx.mock
def test_publication_order_is_checked_again_at_activation(
    tmp_path, v2_manager, release_signer
):
    earlier = _schema_v2_bundle(tmp_path / "first", signer=release_signer)
    later = _schema_v2_bundle(
        tmp_path / "second", kb_version="2.1.0", signer=release_signer
    )
    respx.get(v2_manager._default_manifest_url).mock(
        side_effect=[
            httpx.Response(200, json=_signed_pointer(earlier, release_signer)),
            httpx.Response(
                200,
                json=_signed_pointer(
                    later, release_signer, published_at="2026-08-03T00:00:00Z"
                ),
            ),
        ]
    )
    _mock_v2_objects(earlier)
    _mock_v2_objects(later)
    download_file = v2_manager._download_file
    installed = []

    def complete_later_release_while_downloading_earlier(url, *args, **kwargs):
        if url == earlier[0]["duckdb"]["url"]:
            installed.append(v2_manager.download())
        return download_file(url, *args, **kwargs)

    with patch.object(
        v2_manager,
        "_download_file",
        side_effect=complete_later_release_while_downloading_earlier,
    ):
        with pytest.raises(KBError, match="older than the accepted publication"):
            v2_manager.download()

    assert len(installed) == 1
    active, manifest = v2_manager.resolve_v2_catalog()
    assert active == installed[0]
    assert manifest.kb_version == "2.1.0"
    assert list(active.parent.parent.iterdir()) == [active.parent]


@respx.mock
@pytest.mark.parametrize("exact_version", [False, True], ids=["latest", "version"])
@pytest.mark.parametrize(
    ("size_delta", "checksum", "error"),
    [
        (-1, None, "Decompressed KB size does not match"),
        (1, None, "Decompressed KB size does not match"),
        (0, "0" * 64, "Decompressed KB SHA-256 does not match"),
    ],
)
def test_signed_installed_duckdb_mismatch_preserves_active_catalog(
    tmp_path, v2_manager, release_signer, size_delta, checksum, error, exact_version
):
    original = _schema_v2_bundle(tmp_path / "first", signer=release_signer)
    updated = _schema_v2_bundle(
        tmp_path / "second", kb_version="2.1.0", row=2, signer=release_signer
    )
    pointer = respx.get(v2_manager._default_manifest_url)
    pointer.respond(json=_signed_pointer(original, release_signer))
    _mock_v2_objects(original)
    installed = v2_manager.download()
    active_manifest = v2_manager._local_manifest_path().read_bytes()

    extracted = updated[1].with_name("source.duckdb").read_bytes()
    published = _signed_pointer(
        updated,
        release_signer,
        published_at="2026-08-03T00:00:00Z",
        installed_duckdb={
            "size_bytes": len(extracted) + size_delta,
            "sha256": checksum or hashlib.sha256(extracted).hexdigest(),
        },
    )
    if exact_version:
        _mock_version_release(published)
    else:
        pointer.respond(json=published)
    archive, signature, _ = _mock_v2_objects(updated)

    with pytest.raises(KBError, match=error):
        v2_manager.download(version=updated[0]["kb_version"] if exact_version else None)

    assert archive.called and signature.called
    assert v2_manager.resolve_v2_catalog()[0] == installed
    assert v2_manager._local_manifest_path().read_bytes() == active_manifest
    assert v2_manager.verify()
    assert list(installed.parent.parent.iterdir()) == [installed.parent]


@respx.mock
def test_v2_same_version_reinstall_keeps_the_previous_copy_until_activation(
    tmp_path, v2_manager, release_signer
):
    original = _schema_v2_bundle(tmp_path / "first", signer=release_signer)
    updated = _schema_v2_bundle(tmp_path / "second", row=2, signer=release_signer)
    respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(original, release_signer)
    )
    _mock_v2_objects(original)
    original_path = v2_manager.download()
    original_bytes = original_path.read_bytes()
    original_manifest = v2_manager._local_manifest_path().read_bytes()
    respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(
            updated, release_signer, published_at="2026-08-03T00:00:00Z"
        )
    )
    _mock_v2_objects(updated)
    write_json = v2_manager._write_json_atomic

    def fail_manifest_write(path, data):
        if path == v2_manager._local_manifest_path():
            raise OSError("disk full")
        write_json(path, data)

    with patch.object(
        v2_manager, "_write_json_atomic", side_effect=fail_manifest_write
    ):
        with pytest.raises(KBError, match="disk full"):
            v2_manager.download()
    assert v2_manager.resolve_v2_catalog()[0] == original_path
    assert original_path.read_bytes() == original_bytes
    assert v2_manager._local_manifest_path().read_bytes() == original_manifest
    assert v2_manager.verify()
    assert list(original_path.parent.parent.iterdir()) == [original_path.parent]

    installed = v2_manager.download()
    assert installed == original_path
    _, new_manifest = v2_manager.resolve_v2_catalog()
    assert new_manifest.duckdb.sha256 == updated[0]["duckdb"]["sha256"]
    assert original_path.read_bytes() != original_bytes
    assert list(installed.parent.parent.iterdir()) == [installed.parent]
    assert v2_manager.info()["path"] == str(installed)
    assert v2_manager.verify()


def test_v2_verify_rejects_changed_extracted_duckdb(tmp_path, v2_manager):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    installed = v2_manager.install_prefetched(bundle[1])
    with duckdb.connect(str(installed)) as con:
        con.execute("UPDATE component_catalog SET id = 2")
    with patch("aibom.kb.manager.duckdb.connect") as connect:
        assert v2_manager.verify() is False
        connect.assert_not_called()


def test_scan_keeps_its_database_during_same_version_reinstall(tmp_path, v2_manager):
    original = _schema_v2_bundle(tmp_path / "first")
    newer = _schema_v2_bundle(tmp_path / "second", row=2)
    installed = v2_manager.install_prefetched(original[1])
    _, manifest = v2_manager.resolve_v2_catalog()

    with v2_manager.snapshot_scan_catalog(installed, manifest) as snapshot:
        assert snapshot.samefile(installed)
        assert v2_manager.install_prefetched(newer[1]) == installed
        with duckdb.connect(str(snapshot), read_only=True) as catalog:
            assert catalog.execute("SELECT id FROM component_catalog").fetchone() == (
                1,
            )
        with duckdb.connect(str(installed), read_only=True) as catalog:
            assert catalog.execute("SELECT id FROM component_catalog").fetchone() == (
                2,
            )
        assert v2_manager.verify()
    assert list(installed.parent.parent.iterdir()) == [installed.parent]


def test_recover_catalog_after_interrupted_replacement(tmp_path, v2_manager):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    installed = v2_manager.install_prefetched(bundle[1])
    version_directory = installed.parent
    previous = version_directory.with_name(f".{version_directory.name}.previous")
    version_directory.rename(previous)
    version_directory.mkdir()
    (version_directory / "install.json").write_text("{}", encoding="utf-8")

    assert v2_manager.resolve_v2_catalog()[0] == installed
    assert v2_manager.verify()
    assert list(version_directory.parent.iterdir()) == [version_directory]


def test_previous_generation_layout_remains_readable(tmp_path, v2_manager):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    installed = v2_manager.install_prefetched(bundle[1])
    directory = installed.parent.with_name("install-" + "a" * 32)
    installed.parent.rename(directory)
    path = v2_manager._local_manifest_path()
    manifest = json.loads(path.read_bytes())
    manifest["_local_install"]["generation"] = directory.name
    path.write_text(json.dumps(manifest), encoding="utf-8")

    legacy_database = directory / installed.name
    assert v2_manager.resolve_v2_catalog()[0] == legacy_database
    assert v2_manager.info()["path"] == str(legacy_database)
    assert v2_manager.verify()


def test_v2_verify_rejects_substituted_valid_duckdb(tmp_path, v2_manager):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    other = _schema_v2_bundle(tmp_path / "other", row=2)
    installed = v2_manager.install_prefetched(bundle[1])
    replacement = gzip.decompress(other[2].read_bytes())
    # Same size and schema, so only a byte comparison with the signed archive detects it.
    assert len(replacement) == installed.stat().st_size
    staged = installed.with_name("replacement.duckdb")
    staged.write_bytes(replacement)
    os.replace(staged, installed)
    with patch("aibom.kb.manager.duckdb.connect") as connect:
        assert v2_manager.verify() is False
        connect.assert_not_called()


def test_v2_verify_rejects_extended_extracted_duckdb(tmp_path, v2_manager):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    installed = v2_manager.install_prefetched(bundle[1])
    with installed.open("ab") as output:
        output.write(b"\0" * 4096)
    with pytest.raises(KBError, match="Installed KB size does not match"):
        v2_manager.resolve_v2_catalog()
    with patch("aibom.kb.manager.duckdb.connect") as connect:
        assert v2_manager.verify() is False
        connect.assert_not_called()


def test_v2_reads_previous_signed_flat_cache(tmp_path, v2_manager):
    manifest, local_manifest, artifact, signature, public_key = _schema_v2_bundle(
        tmp_path / "bundle"
    )
    db_path = v2_manager._kb_duckdb_path(manifest["kb_version"])
    db_path.write_bytes(gzip.decompress(artifact.read_bytes()))
    db_path.with_suffix(".duckdb.gz").write_bytes(artifact.read_bytes())
    db_path.with_suffix(".duckdb.gz.sig").write_bytes(signature.read_bytes())
    db_path.with_suffix(".pub").write_bytes(public_key.read_bytes())
    v2_manager._local_manifest_path().write_bytes(local_manifest.read_bytes())
    assert v2_manager.resolve_v2_catalog()[0] == db_path
    assert v2_manager.verify()


@respx.mock
def test_v2_does_not_fall_back_to_different_catalog_for_pin(tmp_path, v2_manager):
    bundle = _schema_v2_bundle(tmp_path / "bundle")
    installed = v2_manager.install_prefetched(bundle[1])
    v2_manager.set_pin("2.1.0")
    pinned_url = f"{_S3_ORIGIN}/aibom/kb/schema-v2/v2.1.0/manifest.json"
    pinned = respx.get(pinned_url).mock(
        return_value=httpx.Response(200, json=bundle[0])
    )
    with pytest.raises(KBError, match="No installed schema-v2 catalog matches"):
        v2_manager.resolve_v2_catalog()
    assert not pinned.called
    with pytest.raises(KBError, match=r"selects KB 2.1.0, not 2.0.0"):
        v2_manager.resolve_v2_catalog(refresh=True)
    assert pinned.call_count == 1
    active = v2_manager._read_local_v2()
    assert active is not None and active.database == installed
    assert v2_manager.configured_pin() == "2.1.0"


@respx.mock
@pytest.mark.parametrize("rehearsal", [False, True], ids=["public", "rehearsal"])
def test_analyze_downloads_pinned_manifest_on_first_use_then_reuses_it(
    tmp_path, v2_manager, release_signer, rehearsal
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    if rehearsal:
        raw, manifest_path, *_ = bundle
        raw.update(artifact_state="rehearsal", authoritative=False)
        manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    pin = f"{_S3_ORIGIN}/aibom/kb/schema-v2/v2.0.0/manifest.json"
    v2_manager.set_pin(pin)
    published = _signed_pointer(bundle, release_signer)
    version_release = _mock_version_release(published)
    objects = _mock_v2_objects(bundle)
    with pytest.raises(KBError, match="No installed schema-v2 catalog matches"):
        v2_manager.resolve_v2_catalog()
    installed, manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert manifest.kb_version == "2.0.0"
    assert v2_manager.resolve_v2_catalog()[0] == installed
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == installed
    v2_manager.set_pin("2.0.0")
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == installed
    assert respx.get(pin).call_count == 1
    assert version_release.call_count == 1
    assert v2_manager._accepted_public_releases() == {}
    assert all(route.call_count == 1 for route in objects)


@respx.mock
@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("missing", r"Failed to fetch KB release\.json"),
        ("signature", "Catalog release metadata verification failed"),
        ("manifest", "Versioned KB manifest checksum does not match"),
        ("version", "Signed release does not match the requested KB version"),
    ],
)
def test_exact_version_requires_valid_release_metadata_before_downloading(
    tmp_path, v2_manager, release_signer, problem, error
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    published = _signed_pointer(bundle, release_signer)
    if problem == "signature":
        published["release"]["signature"] = base64.b64encode(b"invalid").decode("ascii")
    version_release = _mock_version_release(published)
    if problem == "missing":
        version_release.respond(404)
    elif problem == "manifest":
        respx.get(f"{_S3_ORIGIN}/aibom/kb/schema-v2/v2.0.0/manifest.json").respond(
            content=bundle[1].read_bytes() + b"\n"
        )
    elif problem == "version":
        other = _schema_v2_bundle(
            tmp_path / "other", kb_version="2.1.0", signer=release_signer
        )
        version_release.respond(json=_signed_pointer(other, release_signer)["release"])
    archive, *_ = _mock_v2_objects(bundle)

    with pytest.raises(KBError, match=error):
        v2_manager.download(version="2.0.0")

    assert version_release.call_count == 1
    assert not archive.called
    assert v2_manager.resolve_v2_catalog() is None


@respx.mock
def test_clearing_pin_accepts_already_installed_public_release(
    tmp_path, v2_manager, release_signer
):
    bundle = _schema_v2_bundle(tmp_path / "bundle", signer=release_signer)
    published = _signed_pointer(bundle, release_signer)
    _mock_version_release(published)
    archive, *_ = _mock_v2_objects(bundle)
    v2_manager.set_pin("2.0.0")
    installed, _ = v2_manager.resolve_v2_catalog(refresh=True)
    assert v2_manager._accepted_public_releases() == {}

    v2_manager.set_pin(None)
    respx.get(v2_manager._default_manifest_url).respond(json=published)
    assert v2_manager.resolve_v2_catalog(refresh=True)[0] == installed
    assert v2_manager._accepted_public_releases() == {
        "example-public.s3.us-west-2.amazonaws.com": {
            "published_at": "2026-08-02T00:00:00+00:00",
            "payload_sha256": hashlib.sha256(
                base64.b64decode(published["release"]["payload"])
            ).hexdigest(),
        }
    }
    assert archive.call_count == 1


@respx.mock
@pytest.mark.parametrize(
    ("retained_copy", "reuse"),
    [
        ("verified", True),
        ("no-install-metadata", True),
        ("invalid-install-metadata", False),
        ("modified-duckdb", False),
        ("modified-archive", False),
        ("different-release", False),
        ("cache-listing-denied", True),
    ],
)
def test_analyze_reactivates_a_verified_retained_pin(
    tmp_path, v2_manager, release_signer, retained_copy, reuse, monkeypatch
):
    older = _schema_v2_bundle(
        tmp_path / "older", kb_version="2.4.0", signer=release_signer
    )
    latest = _schema_v2_bundle(
        tmp_path / "latest", kb_version="2.5.0", row=2, signer=release_signer
    )
    published = _signed_pointer(
        older, release_signer, published_at="2026-08-01T00:00:00Z"
    )
    pointer = respx.get(v2_manager._default_manifest_url).respond(json=published)
    archive, *_ = _mock_v2_objects(older)
    _mock_v2_objects(latest)
    original = v2_manager.download()
    pointer.respond(json=_signed_pointer(latest, release_signer))
    active = v2_manager.download()
    accepted = v2_manager._accepted_public_releases()

    install_metadata = original.parent / "install.json"
    if retained_copy == "no-install-metadata":
        install_metadata.unlink(missing_ok=True)
    elif retained_copy == "invalid-install-metadata":
        install_metadata.write_text("{}", encoding="utf-8")
    elif retained_copy == "modified-duckdb":
        original.write_bytes(gzip.decompress(latest[2].read_bytes()))
    elif retained_copy == "modified-archive":
        with original.with_suffix(".duckdb.gz").open("ab") as output:
            output.write(b"\0")
    elif retained_copy == "different-release":
        published = _signed_pointer(
            older, release_signer, published_at="2026-08-01T01:00:00Z"
        )
    elif retained_copy == "cache-listing-denied":
        store = original.parent.parent
        iterdir = Path.iterdir

        def deny_store_listing(path):
            if path == store:
                raise PermissionError("Catalog store listing denied")
            return iterdir(path)

        monkeypatch.setattr(Path, "iterdir", deny_store_listing)

    version_release = _mock_version_release(published)
    v2_manager.set_pin("2.4.0")
    selected, manifest = v2_manager.resolve_v2_catalog(refresh=True)

    assert selected == original
    assert sorted(os.listdir(original.parent.parent)) == ["v2.4.0", "v2.5.0"]
    assert archive.call_count == (1 if reuse else 2)
    assert version_release.call_count == 1
    assert pointer.call_count == 2
    assert manifest.kb_version == "2.4.0"
    assert v2_manager._accepted_public_releases() == accepted
    assert active.is_file()
    assert v2_manager.verify()
    identity = json.loads((selected.parent / "install.json").read_bytes())
    assert (
        identity["release_sha256"]
        == hashlib.sha256(base64.b64decode(published["release"]["payload"])).hexdigest()
    )


@respx.mock
def test_analyze_switches_to_pinned_version_despite_recent_channel_check(
    tmp_path, v2_manager, release_signer
):
    latest = _schema_v2_bundle(
        tmp_path / "latest", kb_version="2.1.0", row=2, signer=release_signer
    )
    older = _schema_v2_bundle(tmp_path / "older", signer=release_signer)
    pointer = respx.get(v2_manager._default_manifest_url).respond(
        json=_signed_pointer(latest, release_signer)
    )
    _mock_v2_objects(latest)
    active, _ = v2_manager.resolve_v2_catalog(refresh=True)
    v2_manager.set_pin("2.0.0")
    version_release = _mock_version_release(
        _signed_pointer(older, release_signer, published_at="2026-08-01T00:00:00.000Z")
    )
    objects = _mock_v2_objects(older)

    installed, manifest = v2_manager.resolve_v2_catalog(refresh=True)
    assert manifest.kb_version == "2.0.0"
    assert installed != active
    assert v2_manager.resolve_v2_catalog()[0] == installed
    assert (pointer.call_count, version_release.call_count) == (1, 1)
    assert all(route.call_count == 1 for route in objects)


def test_v2_prefetched_private_catalog_is_not_replaced_by_public_pointer(
    tmp_path, v2_manager
):
    manifest, local_manifest, *_ = _schema_v2_bundle(tmp_path / "bundle")
    local_manifest.write_text(
        json.dumps(manifest).replace(
            _S3_ORIGIN, "https://private-bucket.s3.us-east-1.amazonaws.com"
        ),
        encoding="utf-8",
    )
    installed = v2_manager.install_prefetched(local_manifest)
    with patch.object(v2_manager, "_client") as client:
        assert v2_manager.resolve_v2_catalog()[0] == installed
        client.assert_not_called()


@respx.mock
def test_v2_unsigned_prefetch_can_be_used_offline(tmp_path, v2_manager):
    manifest, local_manifest, *_ = _schema_v2_bundle(tmp_path / "bundle")
    manifest["artifact_state"] = "rehearsal"
    manifest["authoritative"] = False
    manifest["signature"].update(
        algorithm="disabled", key_id="disabled", public_key_url=""
    )
    local_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    pointer = respx.get(v2_manager._default_manifest_url).mock(
        return_value=httpx.Response(200, json=manifest)
    )
    with pytest.raises(KBError, match="requires valid signed release metadata"):
        v2_manager.download()
    installed = v2_manager.install_prefetched(local_manifest, allow_unsigned=True)
    assert v2_manager.resolve_v2_catalog()[0] == installed
    assert pointer.call_count == 1
    assert not v2_manager.verify()  # The verify command still requires a signature.


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/aibom/kb/manifest.json",
        f"{_S3_ORIGIN}/aibom/kb/../manifest.json",
        f"{_S3_ORIGIN}/aibom/kb/manifest.json?query=x",
    ],
)
def test_v2_download_validates_manifest_url_before_network(url, v2_manager):
    v2_manager._default_manifest_url = url
    with patch.object(v2_manager, "_client") as client:
        with pytest.raises(KBError, match="direct regional S3 HTTPS URL"):
            v2_manager.download()
        client.assert_not_called()


@respx.mock
def test_v2_download_refuses_redirects_and_oversize_manifests(v2_manager):
    respx.get(v2_manager._default_manifest_url).mock(
        side_effect=[
            httpx.Response(
                302, headers={"Location": "https://example.com/manifest.json"}
            ),
            httpx.Response(200, headers={"Content-Length": "1048577"}, content=b"{}"),
        ]
    )
    with pytest.raises(KBError, match="302"):
        v2_manager.download()
    with pytest.raises(KBError, match="exceeds the .* limit"):
        v2_manager.download()


def test_kb_manager_request_build_calls_endpoint_and_payload():
    mgr = KBManager()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "request": {"request_id": "req-1", "state": "queued"},
        "coalesced": False,
        "quota_remaining": 9,
    }
    mock_resp.is_error = False
    mock_resp.headers = {
        "x-ratelimit-limit": "10",
        "x-ratelimit-remaining": "9",
        "x-ratelimit-reset": "1234",
    }
    mock_resp.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.post.return_value = mock_resp
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None

    with patch("aibom.kb.manager.httpx.Client", return_value=mock_client):
        out = mgr.request_build(
            "pypi",
            "openai",
            ["openai.OpenAI"],
            api_key="k",
            api_base="https://api.example",
        )

    expected_url = "https://api.example/api/v1/aibom/kb/requests"
    mock_client.post.assert_called_once()
    call_kw = mock_client.post.call_args
    assert call_kw[0][0] == expected_url
    assert call_kw[1]["json"] == {
        "ecosystem": "pypi",
        "package_name": "openai",
        "symbols": ["openai.OpenAI"],
    }
    headers = call_kw[1]["headers"]
    assert headers["x-cisco-ai-defense-tenant-api-key"] == "k"
    assert headers["Content-Type"] == "application/json"
    assert out["request"]["request_id"] == "req-1"
    assert out["rate_limit"] == {
        "limit": "10",
        "remaining": "9",
        "reset": "1234",
    }


def test_kb_manager_request_build_missing_api_key_raises():
    mgr = KBManager()
    env = {k: v for k, v in os.environ.items() if k != "CISCO_AI_DEFENSE_API_KEY"}
    with patch.dict(os.environ, env, clear=True):
        with pytest.raises(KBError, match="API key required"):
            mgr.request_build(
                "pypi",
                "x",
                ["x.Client"],
                api_key=None,
                api_base="https://api.example",
            )


def test_kb_manager_request_build_missing_api_base_raises():
    mgr = KBManager()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"CISCO_AI_DEFENSE_API_BASE", "CISCO_AI_DEFENSE_API_KEY"}
    }
    with patch.dict(os.environ, env, clear=True):
        with pytest.raises(KBError, match="API base URL required"):
            mgr.request_build("pypi", "x", ["x.Client"], api_key="k")


def test_kb_manager_download_uses_schema_v2_default_manifest():
    env = {k: v for k, v in os.environ.items() if k != "CISCO_AIBOM_MANIFEST_URL"}
    with patch.dict(os.environ, env, clear=True):
        mgr = KBManager()
        assert (
            mgr._selected_manifest_url(version=None, url=None) == DEFAULT_MANIFEST_URL
        )


def test_kb_manager_check_uses_schema_v2_default_manifest():
    env = {k: v for k, v in os.environ.items() if k != "CISCO_AIBOM_MANIFEST_URL"}
    with patch.dict(os.environ, env, clear=True):
        mgr = KBManager()
        assert (
            mgr._selected_manifest_url(version=None, url=None) == DEFAULT_MANIFEST_URL
        )


def test_kb_manager_request_status_calls_get_endpoint():
    mgr = KBManager()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "request_id": "rid",
        "state": "available",
        "requests": [],
    }
    mock_resp.is_error = False
    mock_resp.headers = {}
    mock_resp.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.get.return_value = mock_resp
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None

    with patch("aibom.kb.manager.httpx.Client", return_value=mock_client):
        out = mgr.request_status(
            "rid",
            api_key="k",
            api_base="https://api.example",
        )

    expected = "https://api.example/api/v1/aibom/kb/requests/rid"
    mock_client.get.assert_called_once_with(
        expected,
        headers={"x-cisco-ai-defense-tenant-api-key": "k"},
    )
    assert out["request_id"] == "rid"
    assert out["state"] == "available"


def test_kb_manager_list_requests_returns_list():
    mgr = KBManager()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "requests": [
            {"id": "a", "status": "x"},
            {"id": "b"},
        ]
    }
    mock_resp.is_error = False
    mock_resp.headers = {}
    mock_resp.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.get.return_value = mock_resp
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None

    with patch("aibom.kb.manager.httpx.Client", return_value=mock_client):
        items = mgr.list_requests(api_key="k", api_base="https://api.example")

    expected = "https://api.example/api/v1/aibom/kb/requests"
    mock_client.get.assert_called_once_with(
        expected,
        headers={"x-cisco-ai-defense-tenant-api-key": "k"},
        params={"limit": 50},
    )
    assert items == [
        {"id": "a", "status": "x"},
        {"id": "b"},
    ]


def test_kb_manager_list_requests_accepts_plain_list():
    mgr = KBManager()
    mock_resp = MagicMock()
    mock_resp.json.return_value = [{"r": 1}]
    mock_resp.is_error = False
    mock_resp.headers = {}
    mock_resp.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.get.return_value = mock_resp
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None

    with patch("aibom.kb.manager.httpx.Client", return_value=mock_client):
        items = mgr.list_requests(api_key="k", api_base="https://api.example")
    assert items == [{"r": 1}]


def test_kb_error_is_exception_subclass():
    assert issubclass(KBError, Exception)
    e = KBError("msg")
    assert str(e) == "msg"
