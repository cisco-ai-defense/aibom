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
import binascii
import errno
import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Iterator
from urllib.parse import urlsplit, urlunsplit

import duckdb
import httpx
import platformdirs
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils
from filelock import FileLock, Timeout
from packaging.version import InvalidVersion, Version
from pydantic import ValidationError

from ..utils.version import resolve_package_version
from .manifest import (
    KBInstalledDuckDB,
    KBManifest,
    KBManifestIndex,
    KBManifestV2,
    KBReleaseEnvelope,
    KBReleaseMetadata,
)
from .vocabulary import CONCEPTS, SCHEMA_VERSION, VOCABULARY_VERSION, schema_major

LOGGER = logging.getLogger(__name__)

DEFAULT_MANIFEST_URL = (
    "https://cisco-ai-defense-public.s3.us-west-2.amazonaws.com/"
    "aibom/kb/manifest.json"
)
DEFAULT_API_BASE: str | None = None
HTTP_TIMEOUT = httpx.Timeout(120.0)
MANIFEST_TIMEOUT = httpx.Timeout(5.0)
MANIFEST_BODY_SECONDS = 10.0
CATALOG_CHECK_INTERVAL_SECONDS = 24 * 60 * 60
MAX_REDIRECTS = 3
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_RELEASE_BYTES = 64 * 1024
MAX_LOCAL_METADATA_BYTES = 16 * 1024
MAX_SIGNATURE_BYTES = 64 * 1024
MAX_PUBLIC_KEY_BYTES = 64 * 1024
MAX_COMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 16 * 1024 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
_DIRECT_S3_HOST = re.compile(
    r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]\.s3\."
    r"[a-z]{2}-[a-z0-9-]+-[0-9]+\.amazonaws\.com$"
)
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_VERSION_MANIFEST = re.compile(
    rf"/aibom/kb/schema-v2/v({_VERSION.pattern})/manifest\.json"
)
_LEGACY_GENERATION = re.compile(r"install-[a-f0-9]{32}")
_LOCAL_INSTALL = "_local_install"
_INSTALL_RECORD = "install.json"

_REGIONAL_ENDPOINT_HINT = (
    "Regional API hosts follow the same pattern as AIBOM_POST_URL — "
    "api.security.cisco.com (US), api.eu.security.cisco.com (EU), "
    "api.apj.security.cisco.com (APJ), api.uae.security.cisco.com (UAE)."
)


class KBError(Exception):
    pass


class _MissingLocalCatalog(KBError):
    """The active manifest points to a catalog whose files are missing."""


@dataclass(frozen=True)
class _VerifiedRelease:
    public_channel: str | None
    published_at: datetime
    payload_sha256: str
    public_key: bytes
    installed_duckdb: KBInstalledDuckDB


@dataclass(frozen=True)
class _LocalV2Catalog:
    manifest: KBManifestV2
    directory: Path
    source_url: str
    allow_unsigned: bool = False
    release_sha256: str = ""
    installed_duckdb: KBInstalledDuckDB | None = None

    @property
    def database(self) -> Path:
        return self.directory / f"kb-{self.manifest.kb_version}.duckdb"


class KBManager:
    def __init__(
        self,
        *,
        manifest_url: str | None = None,
        installed_cli_version: str | None = None,
    ) -> None:
        self._default_manifest_url = (
            manifest_url
            or os.environ.get("CISCO_AIBOM_MANIFEST_URL")
            or DEFAULT_MANIFEST_URL
        )
        self._installed_cli_version = installed_cli_version or resolve_package_version(
            "cisco-aibom"
        )

    def _resolve_manifest_url(self, url: str | None) -> str:
        resolved = url or self._default_manifest_url
        if not resolved:
            raise KBError(
                "KB manifest URL required: pass --url, set "
                "CISCO_AIBOM_MANIFEST_URL, or construct KBManager(manifest_url=...). "
                + _REGIONAL_ENDPOINT_HINT
            )
        return resolved

    def _user_root(self) -> Path:
        return Path(platformdirs.user_data_dir("aibom"))

    def _local_manifest_path(self) -> Path:
        return self._user_root() / "manifest.json"

    def _config_path(self) -> Path:
        return Path(platformdirs.user_config_dir("aibom")) / "kb.json"

    def _local_kb_dir(self) -> Path:
        d = self._user_root() / "catalogs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _compute_sha256(self, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _compressed_path(self, kb_version: str) -> Path:
        return self._local_kb_dir() / f"kb-{kb_version}.duckdb.gz"

    def _signature_path(self, kb_version: str) -> Path:
        return self._local_kb_dir() / f"kb-{kb_version}.duckdb.gz.sig"

    def _public_key_path(self, kb_version: str) -> Path:
        return self._local_kb_dir() / f"kb-{kb_version}.pub"

    def configured_pin(self) -> str | None:
        try:
            raw = self._read_json(
                self._config_path(), MAX_LOCAL_METADATA_BYTES, "KB configuration"
            )
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise KBError(f"Could not read KB configuration: {exc}") from exc
        pin = raw.get("kb_pin")
        if pin is not None and not isinstance(pin, str):
            raise KBError("Pinned KB version or URL must be a string")
        value = pin.strip() if pin else ""
        self._validate_pin(value)
        return value or None

    def _validate_pin(self, value: str) -> None:
        if value.startswith("https://"):
            self._validate_v2_manifest_url(value, field="kb_pin")
        elif value and not _VERSION.fullmatch(value):
            raise KBError("Pinned KB version is invalid")

    def set_pin(self, pin: str | None) -> Path:
        value = pin.strip() if pin else ""
        self._validate_pin(value)
        path = self._config_path()
        try:
            self._write_json_atomic(path, {"kb_pin": value or None})
        except OSError as exc:
            raise KBError(f"Could not write KB configuration: {exc}") from exc
        return path

    def _api_headers(self, api_key: str, *, json_body: bool = False) -> dict[str, str]:
        h: dict[str, str] = {"x-cisco-ai-defense-tenant-api-key": api_key}
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def _validate_direct_s3_url(
        self,
        raw: str,
        *,
        field: str,
        expected_origin: tuple[str, str] | None = None,
    ) -> tuple[str, str]:
        try:
            parsed = urlsplit(raw)
            port = parsed.port
        except ValueError as exc:
            raise KBError(f"{field} is not a valid URL") from exc
        if (
            not raw.startswith("https://")
            or len(raw) > 4096
            or not raw.isascii()
            or any(ord(char) <= 32 or ord(char) == 127 for char in raw)
            or "?" in raw
            or "#" in raw
            or not parsed.hostname
            or port is not None
            or parsed.netloc.lower() != parsed.hostname
            or not _DIRECT_S3_HOST.fullmatch(parsed.hostname)
            or not parsed.path.startswith("/aibom/kb/")
            or parsed.path.count("/aibom/kb/") != 1
            or "//" in parsed.path
            or not re.fullmatch(r"[A-Za-z0-9._/-]+", parsed.path)
            or any(part in {".", ".."} for part in parsed.path.split("/"))
        ):
            raise KBError(
                f"{field} must be a direct regional S3 HTTPS URL under /aibom/kb/"
            )
        origin = (parsed.scheme, parsed.hostname)
        if expected_origin and origin != expected_origin:
            raise KBError(f"{field} must use the manifest's S3 origin")
        return origin

    def _validate_v2_manifest_url(
        self, url: str, *, field: str = "manifest URL"
    ) -> tuple[str, str]:
        origin = self._validate_direct_s3_url(url, field=field)
        if not url.endswith("/manifest.json"):
            raise KBError(f"{field} must end with /manifest.json")
        return origin

    def _validate_https_url(self, raw: str, *, field: str) -> None:
        try:
            parsed = urlsplit(raw)
        except ValueError as exc:
            raise KBError(f"{field} is not a valid URL") from exc
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            raise KBError(f"{field} must be an absolute HTTPS URL")

    def _version_manifest_url(self, pointer_url: str, version: str) -> str:
        if not _VERSION.fullmatch(version):
            raise KBError("Requested KB version is invalid")
        self._validate_v2_manifest_url(pointer_url)
        parsed = urlsplit(pointer_url)
        path = f"/aibom/kb/schema-v2/v{version}/manifest.json"
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))

    def _pinned_manifest_url(self, pin: str) -> str:
        if pin.startswith("https://"):
            return pin
        return self._version_manifest_url(self._resolve_manifest_url(None), pin)

    def _selected_manifest_url(
        self,
        *,
        version: str | None,
        url: str | None,
    ) -> str:
        if version and url:
            raise KBError("Pass either a KB version or manifest URL, not both")
        if url:
            return url
        if version:
            return self._version_manifest_url(self._resolve_manifest_url(None), version)
        pin = self.configured_pin()
        if pin:
            return self._pinned_manifest_url(pin)
        return self._resolve_manifest_url(None)

    def _client(self) -> httpx.Client:
        return httpx.Client(
            timeout=HTTP_TIMEOUT,
            follow_redirects=True,
            max_redirects=MAX_REDIRECTS,
        )

    def _decode_json(self, body: bytes, label: str) -> dict[str, Any]:
        try:
            data = json.loads(body)
            # Do not let an invalid Unicode escape or non-finite value reach activation.
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError) as exc:
            raise KBError(f"{label} is not valid JSON") from exc
        if not isinstance(data, dict):
            raise KBError(f"{label} root must be a JSON object")
        return data

    @contextmanager
    def _open_file(self, path: Path, label: str) -> Iterator[IO[bytes]]:
        # Refuse special files rather than blocking on a FIFO or reading a device.
        if not stat.S_ISREG(path.lstat().st_mode):
            raise KBError(f"{label} must be a regular file: {path}")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        with os.fdopen(os.open(path, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise KBError(f"{label} must be a regular file: {path}")
            yield stream

    def _read_bytes(self, path: Path, limit: int, label: str) -> bytes:
        with self._open_file(path, label) as stream:
            body = stream.read(limit + 1)
        if len(body) > limit:
            raise KBError(f"{label} exceeds the {limit}-byte limit")
        return body

    def _read_json(self, path: Path, limit: int, label: str) -> dict[str, Any]:
        return self._decode_json(self._read_bytes(path, limit, label), label)

    def _write_json_atomic(self, path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(value, output, separators=(",", ":"), ensure_ascii=False)
                output.write("\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _check_response_size(
        self, response: httpx.Response, *, limit: int, label: str
    ) -> None:
        content_length = response.headers.get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError as exc:
                raise KBError(f"{label} has an invalid Content-Length") from exc
            if declared < 0:
                raise KBError(f"{label} has an invalid Content-Length")
            if declared > limit:
                raise KBError(f"{label} exceeds the {limit}-byte limit")

    def _response_bytes(
        self,
        response: httpx.Response,
        *,
        limit: int,
        label: str,
        deadline: float | None = None,
    ) -> bytes:
        self._check_response_size(response, limit=limit, label=label)
        data = bytearray()
        for chunk in response.iter_bytes():
            if deadline is not None and time.monotonic() > deadline:
                raise KBError(f"{label} response timed out")
            if len(data) + len(chunk) > limit:
                raise KBError(f"{label} exceeds the {limit}-byte limit")
            data.extend(chunk)
        return bytes(data)

    @contextmanager
    def _s3_response(
        self, url: str, *, label: str, small: bool = False
    ) -> Iterator[httpx.Response]:
        origin = self._validate_direct_s3_url(url, field=f"{label} URL")
        try:
            with self._client() as client:
                with client.stream(
                    "GET",
                    url,
                    headers={"Accept-Encoding": "identity"},
                    follow_redirects=False,
                    timeout=MANIFEST_TIMEOUT if small else HTTP_TIMEOUT,
                ) as response:
                    self._validate_direct_s3_url(
                        str(response.url),
                        field=f"{label} response URL",
                        expected_origin=origin,
                    )
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise KBError(
                            f"Unexpected {label} status {response.status_code}"
                        )
                    if (
                        response.headers.get("content-encoding", "identity")
                        != "identity"
                    ):
                        raise KBError(f"{label} must not use HTTP content encoding")
                    yield response
        except httpx.HTTPError as exc:
            raise KBError(f"Failed to fetch {label}: {exc}") from exc

    def _get_bytes(self, url: str, *, limit: int, label: str) -> bytes:
        deadline = time.monotonic() + MANIFEST_BODY_SECONDS
        with self._s3_response(url, label=label, small=True) as response:
            return self._response_bytes(
                response, limit=limit, label=label, deadline=deadline
            )

    def _get_manifest(self, url: str) -> dict[str, Any]:
        try:
            source = urlsplit(url)
        except ValueError as exc:
            raise KBError("Invalid KB manifest URL") from exc
        # Legacy manifest indexes may still be hosted on non-S3 URLs.
        if _VERSION_MANIFEST.fullmatch(source.path):
            self._validate_v2_manifest_url(url)
        if source.hostname and _DIRECT_S3_HOST.fullmatch(source.hostname):
            # The legacy distribution can still serve S3 indexes with other filenames.
            return self._decode_json(
                self._get_bytes(url, limit=MAX_MANIFEST_BYTES, label="KB manifest"),
                "KB manifest",
            )
        try:
            with self._client() as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    body = self._response_bytes(
                        resp,
                        limit=MAX_MANIFEST_BYTES,
                        label="KB manifest",
                    )
        except httpx.HTTPError as e:
            LOGGER.error("Failed to fetch manifest from %s: %s", url, e)
            raise KBError(f"Failed to fetch manifest: {e}") from e
        return self._decode_json(body, "Manifest response")

    def _validate_manifest_v2_urls(
        self,
        manifest: KBManifestV2,
        manifest_url: str,
    ) -> None:
        origin = self._validate_v2_manifest_url(manifest_url)
        version_path = _VERSION_MANIFEST.fullmatch(urlsplit(manifest_url).path)
        if version_path and version_path[1] != manifest.kb_version:
            raise KBError(
                f"Manifest URL selects KB {version_path[1]}, not {manifest.kb_version}"
            )
        prefix = f"/aibom/kb/schema-v2/v{manifest.kb_version}/"
        expected = {
            "duckdb.url": prefix + "aibom_catalog.duckdb.gz",
            "signature.url": prefix + "aibom_catalog.duckdb.gz.sig",
            "source_candidate.validation_report_url": (
                prefix + "validation-report.json"
            ),
        }
        values = {
            "duckdb.url": manifest.duckdb.url,
            "signature.url": manifest.signature.url,
            "source_candidate.validation_report_url": (
                manifest.source_candidate.validation_report_url
            ),
        }
        if manifest.signature.algorithm == "ECDSA_SHA_256":
            expected["signature.public_key_url"] = prefix + "cosign.pub"
            values["signature.public_key_url"] = manifest.signature.public_key_url
        for field, value in values.items():
            self._validate_direct_s3_url(
                value,
                field=field,
                expected_origin=origin,
            )
            if urlsplit(value).path != expected[field]:
                raise KBError(f"{field} must resolve to {expected[field]}")
        if manifest.freshness_api:
            self._validate_https_url(
                manifest.freshness_api,
                field="freshness_api",
            )

    def _parse_v2_manifest(
        self, raw: dict[str, Any], manifest_url: str
    ) -> KBManifestV2:
        try:
            manifest = KBManifestV2.model_validate(raw)
        except ValidationError as exc:
            raise KBError(f"Invalid schema-v2 manifest: {exc}") from exc
        self._validate_manifest_v2_urls(manifest, manifest_url)
        self._require_supported_cli(manifest)
        return manifest

    def _v2_distribution(self) -> bool:
        try:
            return Version(self._installed_cli_version).major >= SCHEMA_VERSION
        except InvalidVersion:
            return False

    def _fetch_distribution_manifest(
        self, url: str
    ) -> tuple[dict[str, Any], _VerifiedRelease | None]:
        if not self._v2_distribution():
            return self._get_manifest(url), None
        self._validate_v2_manifest_url(url)
        body = self._get_bytes(url, limit=MAX_MANIFEST_BYTES, label="KB manifest")
        raw = self._decode_json(body, "KB manifest")
        if schema_major(raw.get("schema_version")) != SCHEMA_VERSION:
            raise KBError(
                "CLI 2.x requires a schema-v2 KB manifest. Use the default S3 "
                "channel for V2 or CLI 1.x for the frozen V1 catalog."
            )
        if not _VERSION_MANIFEST.fullmatch(urlsplit(url).path):
            return self._verify_signed_release(raw.get("release"), url)

        manifest = self._parse_v2_manifest(raw, url)
        if manifest.signature.algorithm == "disabled":
            return raw, None
        release_url = url.rsplit("/", 1)[0] + "/release.json"
        envelope = self._decode_json(
            self._get_bytes(
                release_url, limit=MAX_RELEASE_BYTES, label="KB release.json"
            ),
            "KB release.json",
        )
        return self._verify_signed_release(envelope, url, version_manifest_bytes=body)

    def _verify_signed_release(
        self,
        envelope_data: Any,
        source_url: str,
        *,
        version_manifest_bytes: bytes | None = None,
    ) -> tuple[dict[str, Any], _VerifiedRelease]:
        exact_version = version_manifest_bytes is not None
        try:
            envelope = KBReleaseEnvelope.model_validate(envelope_data)
            payload = base64.b64decode(envelope.payload, validate=True)
            release = KBReleaseMetadata.model_validate_json(payload)
            signature = envelope.signature.encode("ascii")
        except ValueError as exc:
            source = "release.json" if exact_version else "pointer"
            raise KBError(
                f"V2 catalog {source} requires valid signed release metadata"
            ) from exc

        # Use the unverified version only to derive an object path on this S3 origin.
        version_url = self._version_manifest_url(source_url, release.kb_version)
        if exact_version and version_url != source_url:
            raise KBError("Signed release does not match the requested KB version")
        if release.version_manifest.url != version_url:
            raise KBError(
                "Signed release must reference the versioned manifest on the same S3 origin"
            )
        public_key_url = version_url.rsplit("/", 1)[0] + "/cosign.pub"
        public_key = self._get_bytes(
            public_key_url, limit=MAX_PUBLIC_KEY_BYTES, label="public key"
        )
        digest = hashlib.sha256(payload).digest()
        try:
            self._verify_v2_signature(digest, signature, public_key)
        except KBError as exc:
            raise KBError(
                f"Catalog release metadata verification failed: {exc}"
            ) from exc
        if envelope.key_id != release.key_id:
            raise KBError(
                "Catalog release envelope key ID does not match the signed payload"
            )

        verified_release = _VerifiedRelease(
            public_channel=(
                None if exact_version else urlsplit(version_url).netloc.lower()
            ),
            published_at=release.published_at,
            payload_sha256=digest.hex(),
            public_key=public_key,
            installed_duckdb=release.installed_duckdb,
        )
        if version_manifest_bytes is None:
            self._check_release_order(
                verified_release, self._accepted_public_releases()
            )
            version_manifest_bytes = self._get_bytes(
                version_url, limit=MAX_MANIFEST_BYTES, label="Versioned KB manifest"
            )
        if (
            hashlib.sha256(version_manifest_bytes).hexdigest()
            != release.version_manifest.sha256
        ):
            raise KBError(
                "Versioned KB manifest checksum does not match the signed release"
            )

        manifest = self._decode_json(version_manifest_bytes, "Versioned KB manifest")
        catalog_signature = manifest.get("signature")
        if (
            manifest.get("schema_version") != release.schema_version
            or manifest.get("kb_version") != release.kb_version
            or (not exact_version and manifest.get("authoritative") is not True)
            or manifest.get("artifact_state")
            != (release.artifact_state or "authoritative")
            or manifest.get("duckdb") != release.duckdb.model_dump()
            or not isinstance(catalog_signature, dict)
            or catalog_signature.get("key_id") != release.key_id
            or catalog_signature.get("algorithm") != envelope.algorithm
            or catalog_signature.get("public_key_url") != public_key_url
        ):
            raise KBError(
                "Versioned KB manifest does not match the signed release metadata"
            )
        return manifest, verified_release

    def _require_supported_cli(self, manifest: KBManifestV2) -> None:
        try:
            installed = Version(self._installed_cli_version)
            required = Version(manifest.min_cli_version)
        except InvalidVersion as exc:
            raise KBError(
                f"Invalid CLI version in distribution contract: {exc}"
            ) from exc
        if installed < required:
            raise KBError(
                "This KB requires a newer CLI "
                f"(installed {installed}, required {required}). "
                "Upgrade with: pip install --upgrade cisco-aibom. "
                f"Manifest: {manifest.duckdb.url.rsplit('/', 1)[0]}/manifest.json"
            )

    def _resolve_api_key(self, api_key: str | None) -> str:
        key = api_key or os.environ.get("CISCO_AI_DEFENSE_API_KEY")
        if not key:
            raise KBError(
                "API key required: pass api_key or set CISCO_AI_DEFENSE_API_KEY"
            )
        return key

    def _resolve_api_base(self, api_base: str | None) -> str:
        base = (
            api_base or os.environ.get("CISCO_AI_DEFENSE_API_BASE") or DEFAULT_API_BASE
        )
        if not base:
            raise KBError(
                "API base URL required: pass --api-base or set "
                "CISCO_AI_DEFENSE_API_BASE. " + _REGIONAL_ENDPOINT_HINT
            )
        return base.rstrip("/")

    def _select_manifest(
        self, index: KBManifestIndex, version: str | None
    ) -> KBManifest:
        if version is None:
            return index.latest
        if index.latest.kb_version == version:
            return index.latest
        for v in index.versions:
            if v.kb_version == version:
                return v
        raise KBError(f"Unknown KB version: {version}")

    def _kb_duckdb_path(self, kb_version: str) -> Path:
        return self._local_kb_dir() / f"kb-{kb_version}.duckdb"

    def _version_newer(self, latest: str, current: str) -> bool:
        if not current:
            return True
        try:
            from packaging.version import Version

            return Version(latest) > Version(current)
        except Exception:
            return latest != current

    def download(
        self,
        version: str | None = None,
        url: str | None = None,
        *,
        allow_unsigned: bool = False,
    ) -> Path:
        manifest_url = self._selected_manifest_url(version=version, url=url)
        raw, release = self._fetch_distribution_manifest(manifest_url)
        if schema_major(raw.get("schema_version")) == SCHEMA_VERSION:
            manifest = self._parse_v2_manifest(raw, manifest_url)
            return self._download_v2(
                manifest,
                source_url=manifest_url,
                allow_unsigned=allow_unsigned,
                release=release,
            )

        return self._download_legacy(raw, version=version)

    def _download_legacy(
        self,
        raw: dict[str, Any],
        *,
        version: str | None,
    ) -> Path:
        try:
            index = KBManifestIndex.model_validate(raw)
        except ValidationError as e:
            LOGGER.error("Invalid manifest schema: %s", e)
            raise KBError(f"Invalid manifest: {e}") from e

        chosen = self._select_manifest(index, version)
        dest = self._kb_duckdb_path(chosen.kb_version)
        expected_hash = chosen.duckdb_sha256.lower()

        try:
            with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                with client.stream("GET", chosen.duckdb_url) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    digest = hashlib.sha256()
                    nbytes = 0
                    with tmp.open("wb") as out:
                        for chunk in resp.iter_bytes():
                            digest.update(chunk)
                            out.write(chunk)
                            nbytes += len(chunk)
                    got = digest.hexdigest().lower()
                    if got != expected_hash:
                        tmp.unlink(missing_ok=True)
                        raise KBError(
                            "SHA-256 checksum mismatch for downloaded KB "
                            f"(expected {expected_hash}, got {got})"
                        )
                    if chosen.size_bytes and nbytes != chosen.size_bytes:
                        tmp.unlink(missing_ok=True)
                        raise KBError(
                            f"Downloaded size {nbytes} does not match "
                            f"manifest size_bytes {chosen.size_bytes}"
                        )
                    tmp.replace(dest)
        except httpx.HTTPError as e:
            LOGGER.error("KB download failed: %s", e)
            raise KBError(f"Failed to download KB: {e}") from e

        self._user_root().mkdir(parents=True, exist_ok=True)
        self._local_manifest_path().write_text(
            chosen.model_dump_json(indent=2),
            encoding="utf-8",
        )
        LOGGER.info("KB %s saved to %s", chosen.kb_version, dest)
        return dest

    def _download_file(
        self,
        url: str,
        destination: Path,
        *,
        limit: int,
        expected_size: int,
        label: str,
    ) -> tuple[bytes, int]:
        digest = hashlib.sha256()
        size = 0
        if expected_size > limit:
            raise KBError(f"{label} exceeds the {limit}-byte limit")
        try:
            with self._s3_response(url, label=label) as response:
                media_type = (
                    response.headers.get("content-type", "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                if media_type != "application/gzip":
                    raise KBError(f"{label} must have Content-Type: application/gzip")
                self._check_response_size(response, limit=expected_size, label=label)
                with destination.open("xb") as output:
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > expected_size:
                            raise KBError(f"{label} exceeds the manifest size")
                        digest.update(chunk)
                        output.write(chunk)
        except OSError as exc:
            raise KBError(f"Failed to fetch {label}: {exc}") from exc
        if size != expected_size:
            raise KBError(
                f"{label} size {size} does not match manifest size_bytes "
                f"{expected_size}"
            )
        return digest.digest(), size

    def _verify_v2_signature(
        self,
        digest: bytes,
        signature_text: bytes,
        public_key_bytes: bytes,
    ) -> None:
        try:
            signature = base64.b64decode(signature_text, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise KBError("Detached signature is not valid base64") from exc
        try:
            public_key = serialization.load_pem_public_key(public_key_bytes)
        except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
            raise KBError("Public key is not valid PEM") from exc
        if not isinstance(public_key, ec.EllipticCurvePublicKey) or not isinstance(
            public_key.curve, ec.SECP256R1
        ):
            raise KBError("Public key must be an ECDSA P-256 key")
        try:
            public_key.verify(
                signature,
                digest,
                ec.ECDSA(utils.Prehashed(hashes.SHA256())),
            )
        except InvalidSignature as exc:
            raise KBError("Detached signature verification failed") from exc

    def _decompress_v2(
        self,
        source: Path,
        destination: Path,
        *,
        expected: KBInstalledDuckDB | None,
    ) -> KBInstalledDuckDB:
        written = 0
        digest = hashlib.sha256()
        try:
            with (
                gzip.open(source, "rb") as compressed,
                destination.open("xb") as output,
            ):
                while chunk := compressed.read(CHUNK_SIZE):
                    written += len(chunk)
                    if written > MAX_DECOMPRESSED_BYTES:
                        raise KBError(
                            "Decompressed KB exceeds the configured size limit"
                        )
                    if expected is not None and written > expected.size_bytes:
                        raise KBError(
                            "Decompressed KB size does not match the signed release"
                        )
                    digest.update(chunk)
                    output.write(chunk)
        except (EOFError, OSError, zlib.error) as exc:
            raise KBError(f"Failed to decompress KB artifact: {exc}") from exc

        sha256 = digest.hexdigest()
        if expected is not None:
            if written != expected.size_bytes:
                raise KBError("Decompressed KB size does not match the signed release")
            if sha256 != expected.sha256:
                raise KBError(
                    "Decompressed KB SHA-256 does not match the signed release"
                )
        if not written:
            raise KBError("Decompressed KB is empty")
        return KBInstalledDuckDB(size_bytes=written, sha256=sha256)

    def _validate_duckdb(self, path: Path) -> None:
        try:
            connection = duckdb.connect(str(path), read_only=True)
            try:
                columns = {
                    str(row[1])
                    for row in connection.execute(
                        "PRAGMA table_info('component_catalog')"
                    ).fetchall()
                }
            finally:
                connection.close()
        except Exception as exc:
            raise KBError(
                f"Downloaded KB is not a readable DuckDB database: {exc}"
            ) from exc
        missing = {"id", "label", "concept", "framework", "sig_name", "type"} - columns
        if missing:
            raise KBError(
                f"Downloaded KB component_catalog is missing columns: {', '.join(sorted(missing))}"
            )

    def _v2_store(self) -> Path:
        catalog_dir = self._user_root() / "catalogs"
        store = catalog_dir / "schema-v2"
        for directory in (catalog_dir, store):
            try:
                if not stat.S_ISDIR(directory.lstat().st_mode):
                    raise KBError(f"Unsafe KB cache directory: {directory}")
            except FileNotFoundError:
                pass
        return store

    def _version_directory(self, version: str) -> Path:
        # Keep distinct version labels separate on case-insensitive filesystems.
        directory = re.sub(r"[A-Z]", lambda match: f"~{ord(match[0]):x}", version)
        return self._v2_store() / f"v{directory}"

    @staticmethod
    def _catalog_directory_exists(directory: Path) -> bool:
        try:
            mode = directory.lstat().st_mode
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(mode):
            raise KBError(f"Unsafe KB cache directory: {directory}")
        return True

    @contextmanager
    def _catalog_lock(self, *, reading: bool = False) -> Iterator[None]:
        root = self._user_root()
        lock_path = root / ".catalog-activation.lock"
        if reading and not lock_path.exists():
            # New version directories are only written after this lock exists.
            yield
            return
        lock = FileLock(lock_path, timeout=10)
        try:
            root.mkdir(parents=True, exist_ok=True)
            lock.acquire()
        except Timeout as exc:
            raise KBError("Timed out waiting for the local catalog cache") from exc
        except OSError as exc:
            raise KBError(f"Could not lock the local catalog cache: {exc}") from exc
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def _stage_v2(self) -> Iterator[Path]:
        try:
            store = self._v2_store()
            store.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.TemporaryDirectory(dir=store, prefix=".download-") as staging:
                yield Path(staging)
        except OSError as exc:
            raise KBError(f"Failed to install KB: {exc}") from exc

    def _validate_signing_policy(
        self, manifest: KBManifestV2, *, allow_unsigned: bool
    ) -> None:
        if manifest.signature.algorithm == "disabled":
            if not allow_unsigned:
                raise KBError(
                    "Unsigned KB artifacts are disabled; use the explicit "
                    "lower-environment override only for rehearsals"
                )
            if manifest.authoritative:
                raise KBError("Authoritative KB artifacts must be signed")

    def _accepted_public_releases(self) -> dict[str, Any]:
        try:
            raw = self._read_json(
                self._local_manifest_path(),
                MAX_MANIFEST_BYTES + MAX_LOCAL_METADATA_BYTES,
                "Local KB manifest",
            )
        except FileNotFoundError:
            return {}
        except OSError as exc:
            raise KBError(
                "Could not read previously accepted catalog publications"
            ) from exc

        install = raw.get(_LOCAL_INSTALL, {})
        releases = (
            install.get("accepted_public_releases", {})
            if isinstance(install, dict)
            else None
        )
        if not isinstance(releases, dict):
            raise KBError("Invalid accepted catalog publication history")
        return releases

    def _check_release_order(
        self, release: _VerifiedRelease, accepted: dict[str, Any]
    ) -> None:
        if release.public_channel is None or release.public_channel not in accepted:
            return
        previous = accepted[release.public_channel]
        try:
            published_at = datetime.fromisoformat(previous["published_at"])
            digest = previous["payload_sha256"]
            if published_at.utcoffset() is None or not re.fullmatch(
                r"[0-9a-f]{64}", digest
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise KBError("Invalid accepted catalog publication record") from exc

        if release.published_at < published_at:
            raise KBError(
                f"Catalog publication {release.published_at.isoformat()} is older than "
                f"the accepted publication {published_at.isoformat()}"
            )
        if release.published_at == published_at and release.payload_sha256 != digest:
            raise KBError("A different catalog release already has that published_at")

    def _retained_install_identity(
        self, local: _LocalV2Catalog, installed_duckdb: KBInstalledDuckDB
    ) -> dict[str, Any]:
        return {
            "kb_version": local.manifest.kb_version,
            "version_manifest_url": self._canonical_manifest_url(local.manifest),
            "release_sha256": local.release_sha256,
            "compressed_sha256": local.manifest.duckdb.sha256,
            "installed_duckdb": installed_duckdb.model_dump(),
        }

    def _recover_v2_replacement(self, directory: Path) -> Path:
        """Recover a previous copy if a process stopped during activation."""
        previous = directory.with_name(f".{directory.name}.previous")
        if not self._catalog_directory_exists(previous):
            return previous
        try:
            active = self._read_json(
                self._local_manifest_path(),
                MAX_MANIFEST_BYTES + MAX_LOCAL_METADATA_BYTES,
                "Local KB manifest",
            )
        except FileNotFoundError:
            active = {}
        if self._catalog_directory_exists(directory):
            try:
                identity = self._read_json(
                    directory / _INSTALL_RECORD,
                    MAX_LOCAL_METADATA_BYTES,
                    "KB installation record",
                )
            except FileNotFoundError:
                identity = {}
            install = active.get(_LOCAL_INSTALL)
            active_duckdb = active.get("duckdb")
            if (
                identity
                and isinstance(install, dict)
                and isinstance(active_duckdb, dict)
                and "generation" not in install
                and active.get("kb_version") == identity.get("kb_version")
                and active_duckdb.get("sha256") == identity.get("compressed_sha256")
                and install.get("release_sha256") == identity.get("release_sha256")
                and install.get("installed_duckdb") == identity.get("installed_duckdb")
            ):
                shutil.rmtree(previous)
                return previous
            shutil.rmtree(directory)
        previous.rename(directory)
        return previous

    def _activate_v2(
        self,
        local: _LocalV2Catalog,
        release: _VerifiedRelease | None,
        *,
        installed_duckdb: KBInstalledDuckDB,
        staged: bool = False,
    ) -> None:
        """Publish the active manifest while the caller holds the catalog lock."""
        version_directory = self._version_directory(local.manifest.kb_version)
        accepted = self._accepted_public_releases()
        if release is not None and release.public_channel is not None:
            # Another download may have completed while this one was being verified.
            self._check_release_order(release, accepted)
            accepted[release.public_channel] = {
                "published_at": release.published_at.isoformat(),
                "payload_sha256": release.payload_sha256,
            }
        raw = local.manifest.model_dump(mode="json")
        install = {
            "source_url": local.source_url,
            "allow_unsigned": local.allow_unsigned,
            "release_sha256": local.release_sha256,
            "installed_duckdb": installed_duckdb.model_dump(),
            "accepted_public_releases": accepted,
        }
        if not staged and _LEGACY_GENERATION.fullmatch(local.directory.name):
            # Preserve the path of a catalog installed by an earlier CLI.
            install["generation"] = local.directory.name
        raw[_LOCAL_INSTALL] = install
        identity = self._retained_install_identity(local, installed_duckdb)
        manifest_path = self._local_manifest_path()

        if not staged:
            self._write_json_atomic(manifest_path, raw)
            try:
                self._write_json_atomic(local.directory / _INSTALL_RECORD, identity)
            except OSError as exc:
                LOGGER.warning("Could not record retained KB installation: %s", exc)
            return

        self._write_json_atomic(local.directory / _INSTALL_RECORD, identity)
        previous = self._recover_v2_replacement(version_directory)
        had_previous = self._catalog_directory_exists(version_directory)
        if had_previous:
            version_directory.rename(previous)
        try:
            local.directory.rename(version_directory)
            try:
                self._write_json_atomic(manifest_path, raw)
            except BaseException:
                version_directory.rename(local.directory)
                raise
        except BaseException:
            if had_previous:
                previous.rename(version_directory)
            raise
        if had_previous:
            shutil.rmtree(previous, ignore_errors=True)

    def _install_v2(
        self,
        manifest: KBManifestV2,
        compressed_part: Path,
        digest: bytes,
        signature_bytes: bytes,
        public_key_bytes: bytes,
        *,
        source_url: str,
        allow_unsigned: bool,
        release: _VerifiedRelease | None = None,
    ) -> Path:
        expected = bytes.fromhex(manifest.duckdb.sha256)
        if digest != expected:
            raise KBError(
                "SHA-256 checksum mismatch for compressed KB "
                f"(expected {manifest.duckdb.sha256}, got {digest.hex()})"
            )
        self._validate_signing_policy(manifest, allow_unsigned=allow_unsigned)
        if manifest.signature.algorithm != "disabled":
            self._verify_v2_signature(digest, signature_bytes, public_key_bytes)

        local = _LocalV2Catalog(
            manifest,
            compressed_part.parent,
            source_url,
            allow_unsigned=manifest.signature.algorithm == "disabled",
            release_sha256=release.payload_sha256 if release else "",
        )
        installed_duckdb = self._decompress_v2(
            compressed_part,
            local.database,
            expected=release.installed_duckdb if release else None,
        )
        self._validate_duckdb(local.database)
        if signature_bytes:
            local.database.with_suffix(".duckdb.gz.sig").write_bytes(signature_bytes)
            local.database.with_suffix(".pub").write_bytes(public_key_bytes)
        with self._catalog_lock():
            self._activate_v2(
                local, release, installed_duckdb=installed_duckdb, staged=True
            )
        return replace(
            local, directory=self._version_directory(manifest.kb_version)
        ).database

    def _download_v2(
        self,
        manifest: KBManifestV2,
        *,
        source_url: str,
        allow_unsigned: bool,
        release: _VerifiedRelease | None = None,
    ) -> Path:
        self._validate_signing_policy(manifest, allow_unsigned=allow_unsigned)
        with self._stage_v2() as directory:
            compressed_part = directory / f"kb-{manifest.kb_version}.duckdb.gz"
            digest, _ = self._download_file(
                manifest.duckdb.url,
                compressed_part,
                limit=MAX_COMPRESSED_BYTES,
                expected_size=manifest.duckdb.size_bytes,
                label="compressed KB",
            )
            signature_bytes = b""
            public_key_bytes = b""
            if manifest.signature.algorithm != "disabled":
                signature_bytes = self._get_bytes(
                    manifest.signature.url,
                    limit=MAX_SIGNATURE_BYTES,
                    label="detached signature",
                ).strip()
                public_key_bytes = (
                    release.public_key
                    if release is not None
                    else self._get_bytes(
                        manifest.signature.public_key_url,
                        limit=MAX_PUBLIC_KEY_BYTES,
                        label="public key",
                    )
                )
            return self._install_v2(
                manifest,
                compressed_part,
                digest,
                signature_bytes,
                public_key_bytes,
                source_url=source_url,
                allow_unsigned=allow_unsigned,
                release=release,
            )

    def install_prefetched(
        self,
        manifest_path: Path,
        *,
        artifact_path: Path | None = None,
        signature_path: Path | None = None,
        public_key_path: Path | None = None,
        allow_unsigned: bool = False,
    ) -> Path:
        """Install prefetched bytes through the production validation path."""

        try:
            raw = self._read_json(
                manifest_path, MAX_MANIFEST_BYTES, "Prefetched manifest"
            )
            manifest = KBManifestV2.model_validate(raw)
        except (OSError, ValidationError) as exc:
            raise KBError(f"Invalid prefetched manifest: {exc}") from exc
        manifest_url = self._canonical_manifest_url(manifest)
        self._validate_manifest_v2_urls(manifest, manifest_url)
        self._require_supported_cli(manifest)
        self._validate_signing_policy(manifest, allow_unsigned=allow_unsigned)
        artifact = artifact_path or manifest_path.parent / "aibom_catalog.duckdb.gz"
        signature = (
            signature_path or manifest_path.parent / "aibom_catalog.duckdb.gz.sig"
        )
        public_key = public_key_path or manifest_path.parent / "cosign.pub"
        with self._stage_v2() as directory:
            if manifest.duckdb.size_bytes > MAX_COMPRESSED_BYTES:
                raise KBError("Prefetched KB exceeds the compressed size limit")
            compressed_part = directory / f"kb-{manifest.kb_version}.duckdb.gz"
            with (
                self._open_file(artifact, "Prefetched compressed KB") as source,
                compressed_part.open("xb") as output,
            ):
                digest = self._digest_catalog_file(
                    source,
                    manifest.duckdb.size_bytes,
                    size_limit=MAX_COMPRESSED_BYTES,
                    label="Compressed KB",
                    output=output,
                )
            signature_bytes = (
                self._read_bytes(
                    signature, MAX_SIGNATURE_BYTES, "Detached signature"
                ).strip()
                if manifest.signature.algorithm != "disabled"
                else b""
            )
            public_key_bytes = (
                self._read_bytes(public_key, MAX_PUBLIC_KEY_BYTES, "Public key")
                if manifest.signature.algorithm != "disabled"
                else b""
            )
            return self._install_v2(
                manifest,
                compressed_part,
                digest,
                signature_bytes,
                public_key_bytes,
                source_url=manifest_url,
                allow_unsigned=allow_unsigned,
            )

    def _canonical_manifest_url(self, manifest: KBManifestV2) -> str:
        return manifest.duckdb.url.rsplit("/", 1)[0] + "/manifest.json"

    def _read_local_v2(
        self, raw: dict[str, Any] | None = None
    ) -> _LocalV2Catalog | None:
        try:
            if raw is None:
                try:
                    raw = self._read_json(
                        self._local_manifest_path(),
                        MAX_MANIFEST_BYTES + MAX_LOCAL_METADATA_BYTES,
                        "Local KB manifest",
                    )
                except FileNotFoundError:
                    return None
            if schema_major(raw.get("schema_version")) != SCHEMA_VERSION:
                # Valid legacy installs do not satisfy a v2-only request.
                KBManifest.model_validate(raw)
                return None
            contract = dict(raw)
            install = contract.pop(_LOCAL_INSTALL, None)
            manifest = KBManifestV2.model_validate(contract)
            if _LOCAL_INSTALL not in raw:
                # Migrate on the next activation; signed flat caches remain readable.
                self._v2_store()  # Ensure the legacy catalogs directory is safe.
                local = _LocalV2Catalog(
                    manifest,
                    self._user_root() / "catalogs",
                    self._canonical_manifest_url(manifest),
                )
            else:
                if not isinstance(install, dict):
                    raise KBError("Invalid local KB installation metadata")
                generation = install.get("generation")
                source_url = install.get("source_url")
                allow_unsigned = install.get("allow_unsigned")
                release_sha256 = install.get("release_sha256", "")
                if (
                    not isinstance(source_url, str)
                    or not isinstance(allow_unsigned, bool)
                    or not isinstance(release_sha256, str)
                ):
                    raise KBError("Invalid local KB installation metadata")
                if "generation" in install:
                    if not isinstance(
                        generation, str
                    ) or not _LEGACY_GENERATION.fullmatch(generation):
                        raise KBError("Invalid legacy KB installation directory")
                    directory = self._v2_store() / generation
                else:
                    directory = self._version_directory(manifest.kb_version)
                    self._recover_v2_replacement(directory)
                if not self._catalog_directory_exists(directory):
                    raise _MissingLocalCatalog(
                        f"Installed KB directory is missing: {directory}"
                    )
                installed_duckdb = (
                    KBInstalledDuckDB.model_validate(install["installed_duckdb"])
                    if "installed_duckdb" in install
                    else None
                )
                local = _LocalV2Catalog(
                    manifest,
                    directory,
                    source_url,
                    allow_unsigned=allow_unsigned,
                    release_sha256=release_sha256,
                    installed_duckdb=installed_duckdb,
                )
                if allow_unsigned != (manifest.signature.algorithm == "disabled"):
                    raise KBError(
                        "Invalid local unsigned KB installation authorization"
                    )
            self._validate_manifest_v2_urls(manifest, local.source_url)
            self._require_supported_cli(manifest)
            self._validate_signing_policy(manifest, allow_unsigned=local.allow_unsigned)
            return local
        except (OSError, ValidationError) as exc:
            raise KBError(f"Invalid local KB installation: {exc}") from exc

    def _digest_catalog_file(
        self,
        source: IO[bytes],
        expected_size: int,
        *,
        size_limit: int,
        label: str,
        output: IO[bytes] | None = None,
    ) -> bytes:
        if expected_size > size_limit:
            raise KBError(f"{label} exceeds the configured size limit")
        size_error = f"{label} size does not match manifest size_bytes"
        if os.fstat(source.fileno()).st_size != expected_size:
            raise KBError(size_error)
        digest = hashlib.sha256()
        remaining = expected_size
        while remaining:
            chunk = source.read(min(remaining, CHUNK_SIZE))
            if not chunk:
                raise KBError(size_error)
            remaining -= len(chunk)
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if source.read(1):
            raise KBError(size_error)
        return digest.digest()

    def _check_installed_database(self, database: Path) -> None:
        # A scan may use only the installed file, not a symlink or adjacent WAL.
        try:
            if not stat.S_ISREG(database.lstat().st_mode):
                raise KBError("Installed KB database must be a regular file")
            try:
                database.with_suffix(".duckdb.wal").lstat()
            except FileNotFoundError:
                return
            raise KBError("Unexpected write-ahead log beside verified KB database")
        except FileNotFoundError as exc:
            raise _MissingLocalCatalog(
                f"Installed KB database is missing: {database}"
            ) from exc
        except OSError as exc:
            raise KBError(f"Could not open installed knowledge base: {exc}") from exc

    def _verify_installed_v2(self, local: _LocalV2Catalog) -> None:
        expected = local.installed_duckdb
        if expected is None:
            # Installs made before we recorded the extracted digest have the signed bundle.
            self._verify_cached_v2(local)
            return

        database = local.database
        self._check_installed_database(database)
        try:
            with self._open_file(database, "Installed KB") as source:
                digest = self._digest_catalog_file(
                    source,
                    expected.size_bytes,
                    size_limit=MAX_DECOMPRESSED_BYTES,
                    label="Installed KB",
                )
        except FileNotFoundError as exc:
            raise _MissingLocalCatalog(
                f"Installed KB database is missing: {database}"
            ) from exc
        except OSError as exc:
            raise KBError(f"Failed to verify installed KB: {exc}") from exc
        if digest.hex() != expected.sha256:
            raise KBError("SHA-256 checksum mismatch for installed KB")

    def _verify_cached_v2(
        self, local: _LocalV2Catalog, *, release: _VerifiedRelease | None = None
    ) -> None:
        manifest = local.manifest
        database = local.database
        if release is None:
            self._check_installed_database(database)
        else:
            self._verify_installed_v2(
                replace(local, installed_duckdb=release.installed_duckdb)
            )
        try:
            with self._open_file(
                database.with_suffix(".duckdb.gz"), "Compressed KB"
            ) as source:
                digest = self._digest_catalog_file(
                    source,
                    manifest.duckdb.size_bytes,
                    size_limit=MAX_COMPRESSED_BYTES,
                    label="Compressed KB",
                )
                if digest.hex() != manifest.duckdb.sha256:
                    raise KBError("SHA-256 checksum mismatch for cached compressed KB")
                if manifest.signature.algorithm != "disabled":
                    public_key = self._read_bytes(
                        database.with_suffix(".pub"), MAX_PUBLIC_KEY_BYTES, "Public key"
                    )
                    if release is not None and public_key != release.public_key:
                        raise KBError(
                            "Cached KB public key does not match the signed release"
                        )
                    self._verify_v2_signature(
                        digest,
                        self._read_bytes(
                            database.with_suffix(".duckdb.gz.sig"),
                            MAX_SIGNATURE_BYTES,
                            "Detached signature",
                        ).strip(),
                        public_key,
                    )
                if release is not None:
                    # Both files already match the authenticated compressed and extracted digests.
                    return
                source.seek(0)
                with (
                    gzip.GzipFile(fileobj=source, mode="rb") as compressed,
                    self._open_file(database, "Extracted KB") as extracted,
                ):
                    size = 0
                    while chunk := compressed.read(CHUNK_SIZE):
                        size += len(chunk)
                        if size > MAX_DECOMPRESSED_BYTES:
                            raise KBError(
                                "Decompressed KB exceeds the configured size limit"
                            )
                        if extracted.read(len(chunk)) != chunk:
                            raise KBError(
                                "Extracted KB does not match the compressed artifact"
                            )
                    if extracted.read(1):
                        raise KBError(
                            "Extracted KB does not match the compressed artifact"
                        )
        except (OSError, EOFError, zlib.error) as exc:
            raise KBError(f"Failed to verify cached KB: {exc}") from exc

    def _retained_directories(self, version: str) -> Iterator[Path]:
        directory = self._version_directory(version)
        yield directory
        # Read earlier CLI installations in place. New installs use the version directory.
        try:
            for candidate in directory.parent.iterdir():
                if _LEGACY_GENERATION.fullmatch(candidate.name):
                    yield candidate
        except FileNotFoundError:
            pass
        except OSError as exc:
            LOGGER.debug("Could not list retained KB installations: %s", exc)

    def _reuse_retained_v2(
        self, manifest: KBManifestV2, source_url: str, release: _VerifiedRelease
    ) -> Path | None:
        with self._catalog_lock():
            for directory in self._retained_directories(manifest.kb_version):
                local = _LocalV2Catalog(
                    manifest,
                    directory,
                    source_url,
                    release_sha256=release.payload_sha256,
                    installed_duckdb=release.installed_duckdb,
                )
                try:
                    if not _LEGACY_GENERATION.fullmatch(directory.name):
                        self._recover_v2_replacement(directory)
                    if not self._catalog_directory_exists(directory):
                        continue
                    try:
                        record = self._read_json(
                            directory / _INSTALL_RECORD,
                            MAX_LOCAL_METADATA_BYTES,
                            "Retained KB installation",
                        )
                    except FileNotFoundError:
                        # Older caches can be reused by verifying the saved bundle.
                        record = None
                    if (
                        record is not None
                        and record
                        != self._retained_install_identity(
                            local, release.installed_duckdb
                        )
                    ):
                        continue
                    self._verify_cached_v2(local, release=release)
                except (KBError, OSError) as exc:
                    LOGGER.debug(
                        "Skipping retained KB installation at %s: %s", directory, exc
                    )
                    continue
                self._activate_v2(
                    local, release, installed_duckdb=release.installed_duckdb
                )
                return local.database
        return None

    def _matches_pin(self, local: _LocalV2Catalog, pin: str) -> bool:
        if pin.startswith("https://"):
            return pin in {
                local.source_url,
                self._canonical_manifest_url(local.manifest),
            }
        return pin == local.manifest.kb_version

    def resolve_v2_catalog(
        self, *, refresh: bool = False
    ) -> tuple[Path, KBManifestV2] | None:
        """Select a V2 catalog and, when online, install a missing pin or check S3."""
        pin = self.configured_pin()
        online = refresh and self._v2_distribution()
        missing_install = False
        try:
            with self._catalog_lock(reading=True):
                local = self._read_local_v2()
                if local and pin and not self._matches_pin(local, pin):
                    local = None
                if local:
                    self._verify_installed_v2(local)
        except _MissingLocalCatalog as exc:
            if not online:
                raise KBError(
                    f"{exc}. Run `cisco-aibom kb download` to reinstall it."
                ) from exc
            # Keep the active manifest on disk so a reinstall preserves publication history.
            local = None
            missing_install = True

        if pin and local is None:
            if not online:
                raise KBError(
                    f"No installed schema-v2 catalog matches KB pin {pin}. "
                    "Run `cisco-aibom kb download` to install it."
                )
            url = self._pinned_manifest_url(pin)
            raw, release = self._fetch_distribution_manifest(url)
            manifest = self._parse_v2_manifest(raw, url)
            if release is not None and release.public_channel is None:
                retained = self._reuse_retained_v2(manifest, url, release)
                if retained is not None:
                    return retained, manifest
            database = self._download_v2(
                manifest,
                source_url=url,
                allow_unsigned=False,
                release=release,
            )
            return database, manifest
        if online and not pin:
            return self._refresh_scan_catalog(local, require_install=missing_install)
        return (local.database, local.manifest) if local else None

    @contextmanager
    def snapshot_scan_catalog(
        self, database: Path, manifest: KBManifestV2
    ) -> Iterator[Path]:
        """Keep the selected database available if its version is reinstalled mid-scan."""
        if database.parent != self._version_directory(manifest.kb_version):
            yield database
            return
        with tempfile.TemporaryDirectory(
            dir=database.parent.parent, prefix=".scan-"
        ) as temp:
            snapshot = Path(temp) / database.name
            try:
                with self._catalog_lock(reading=True):
                    self._recover_v2_replacement(database.parent)
                    record = self._read_json(
                        database.parent / _INSTALL_RECORD,
                        MAX_LOCAL_METADATA_BYTES,
                        "KB installation record",
                    )
                    if record.get("compressed_sha256") != manifest.duckdb.sha256:
                        raise KBError(
                            "The installed catalog changed before the scan started. Retry the scan."
                        )
                    self._check_installed_database(database)
                    try:
                        os.link(database, snapshot, follow_symlinks=False)
                    except OSError as exc:
                        if exc.errno not in (errno.ENOTSUP, errno.EPERM, errno.EXDEV):
                            raise
                        with (
                            self._open_file(database, "Installed KB") as source,
                            snapshot.open("xb") as target,
                        ):
                            shutil.copyfileobj(source, target, CHUNK_SIZE)
                    self._check_installed_database(snapshot)
            except OSError as exc:
                raise KBError(
                    f"Could not open the selected catalog for this scan: {exc}"
                ) from exc
            yield snapshot

    def _refresh_scan_catalog(
        self, local: _LocalV2Catalog | None, *, require_install: bool = False
    ) -> tuple[Path, KBManifestV2] | None:
        url = self._resolve_manifest_url(None)
        check_path = self._user_root() / "catalog-check.json"
        if local:
            installed = (local.database, local.manifest)
            try:
                check = self._read_json(
                    check_path, MAX_LOCAL_METADATA_BYTES, "KB refresh record"
                )
            except (KBError, OSError):
                check = {}
            now = time.time()
            checked_at = check.get("checked_at")
            if (
                type(checked_at) in (int, float)
                and now - CATALOG_CHECK_INTERVAL_SECONDS < checked_at <= now
                and check.get("manifest_url") == url
                and check.get("database") == str(installed[0])
                and check.get("sha256") == local.manifest.duckdb.sha256
                and check.get("release_sha256") == local.release_sha256
            ):
                return installed
        else:
            installed = None

        try:
            raw, release = self._fetch_distribution_manifest(url)
            manifest = self._parse_v2_manifest(raw, url)
            release_sha256 = release.payload_sha256 if release else ""
            if (
                local
                and manifest == local.manifest
                and release_sha256 == local.release_sha256
                and (
                    release is None
                    or release.public_channel is None
                    or local.installed_duckdb == release.installed_duckdb
                )
            ):
                self._validate_signing_policy(manifest, allow_unsigned=False)
                if (
                    release is not None
                    and release.public_channel is not None
                    and local.source_url != url
                ):
                    with self._catalog_lock():
                        self._verify_cached_v2(local, release=release)
                        self._activate_v2(
                            replace(local, source_url=url),
                            release,
                            installed_duckdb=release.installed_duckdb,
                        )
                database = local.database
            else:
                database = self._download_v2(
                    manifest,
                    source_url=url,
                    allow_unsigned=False,
                    release=release,
                )
        except KBError as exc:
            if require_install:
                raise
            if local:
                LOGGER.warning(
                    "Using installed catalog %s after a failed refresh. %s",
                    local.manifest.kb_version,
                    exc,
                )
            else:
                LOGGER.warning(
                    "Continuing without a knowledge base after a failed refresh. %s",
                    exc,
                )
            return installed

        try:
            self._write_json_atomic(
                check_path,
                {
                    "checked_at": time.time(),
                    "manifest_url": url,
                    "database": str(database),
                    "sha256": manifest.duckdb.sha256,
                    "release_sha256": release_sha256,
                },
            )
        except OSError as exc:
            LOGGER.warning("Could not save the knowledge base refresh record: %s", exc)
        return database, manifest

    def check(self) -> dict[str, Any]:
        manifest_url = self._selected_manifest_url(version=None, url=None)
        raw, release = self._fetch_distribution_manifest(manifest_url)
        if schema_major(raw.get("schema_version")) == SCHEMA_VERSION:
            manifest = self._parse_v2_manifest(raw, manifest_url)
            local = None
            try:
                with self._catalog_lock(reading=True):
                    local = self._read_local_v2()
            except KBError as exc:
                LOGGER.debug("Could not read installed KB for comparison: %s", exc)
            current_ver = local.manifest.kb_version if local else ""
            current_release = local.release_sha256 if local else ""
            return {
                "current_version": current_ver,
                "latest_version": manifest.kb_version,
                "update_available": current_ver != manifest.kb_version
                or (release is not None and current_release != release.payload_sha256),
                "download_url": manifest.duckdb.url,
                "build_type": manifest.build_type,
                "parent_kb_version": manifest.parent_kb_version,
            }
        try:
            index = KBManifestIndex.model_validate(raw)
        except ValidationError as e:
            raise KBError(f"Invalid manifest: {e}") from e

        latest_ver = index.latest.kb_version
        download_url = index.latest.duckdb_url
        current_ver = ""
        mp = self._local_manifest_path()
        if mp.exists():
            try:
                installed = KBManifest.model_validate(
                    json.loads(mp.read_text(encoding="utf-8"))
                )
                current_ver = installed.kb_version
            except (json.JSONDecodeError, ValidationError) as e:
                LOGGER.warning("Could not read local KB manifest: %s", e)

        update_available = self._version_newer(latest_ver, current_ver)
        return {
            "current_version": current_ver,
            "latest_version": latest_ver,
            "update_available": update_available,
            "download_url": download_url,
        }

    def info(self) -> dict[str, Any]:
        with self._catalog_lock(reading=True):
            return self._info()

    def _info(self) -> dict[str, Any]:
        mp = self._local_manifest_path()
        try:
            manifest = self._read_json(
                mp, MAX_MANIFEST_BYTES + MAX_LOCAL_METADATA_BYTES, "Local KB manifest"
            )
        except FileNotFoundError as e:
            raise KBError("No local KB manifest found; run download first") from e
        except OSError as e:
            raise KBError(f"Invalid local manifest: {e}") from e

        manifest_schema = schema_major(manifest.get("schema_version"))
        if manifest_schema == SCHEMA_VERSION:
            if manifest.get("artifact_state") == "candidate":
                version, db_path = self._schema_v2_info_source(manifest, mp)
            else:
                local = self._read_local_v2(manifest)
                assert local is not None
                self._check_installed_database(local.database)
                version, db_path = local.manifest.kb_version, local.database
            schema_version = manifest.get("schema_version")
            vocabulary_version = manifest.get("vocabulary_version")
        else:
            try:
                legacy = KBManifest.model_validate(manifest)
            except ValidationError as e:
                raise KBError(f"Invalid local manifest: {e}") from e
            version = legacy.kb_version
            db_path = self._kb_duckdb_path(version)
            schema_version = legacy.schema_version
            vocabulary_version = legacy.vocabulary_version

        if not db_path.exists():
            raise KBError(f"Local KB file missing at {db_path}")

        stat = db_path.stat()
        sha256 = self._compute_sha256(db_path)
        try:
            con = duckdb.connect(str(db_path), read_only=True)
            try:
                row = con.execute("SELECT COUNT(*) FROM component_catalog").fetchone()
                entity_count = int(row[0]) if row else 0
            finally:
                con.close()
        except Exception as e:
            LOGGER.error("Failed to query entity count: %s", e)
            raise KBError(f"Failed to query KB database: {e}") from e

        last_modified = datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat()
        info: dict[str, Any] = {
            "version": version,
            "path": str(db_path.resolve()),
            "sha256": sha256,
            "size_bytes": stat.st_size,
            "entity_count": entity_count,
            "last_modified": last_modified,
        }
        if manifest_schema == SCHEMA_VERSION:
            info.update(
                {
                    "schema_version": schema_version,
                    "vocabulary_version": (
                        vocabulary_version
                        if isinstance(vocabulary_version, str) and vocabulary_version
                        else VOCABULARY_VERSION
                    ),
                    "concept_count": len(CONCEPTS),
                    "concepts": ", ".join(CONCEPTS),
                }
            )
        return info

    def output_metadata(self) -> dict[str, Any]:
        """Return stable KB/CLI identity without opening the DuckDB file."""

        metadata: dict[str, Any] = {
            "kb_version": "",
            "build_type": "",
            "schema_version": "",
            "cli_version": self._installed_cli_version,
        }
        path = self._local_manifest_path()
        try:
            raw = self._read_json(
                path, MAX_MANIFEST_BYTES + MAX_LOCAL_METADATA_BYTES, "Local KB manifest"
            )
        except (KBError, OSError):
            return metadata
        metadata.update(
            {
                "kb_version": raw.get("kb_version") or raw.get("build_id") or "",
                "build_type": raw.get("build_type") or "legacy",
                "schema_version": raw.get("schema_version") or "",
            }
        )
        return metadata

    def _schema_v2_info_source(
        self,
        manifest: dict[str, Any],
        manifest_path: Path,
    ) -> tuple[str, Path]:
        """Resolve offline display identity and DuckDB path for schema v2."""

        raw_version = manifest.get("kb_version") or manifest.get("build_id")
        if not isinstance(raw_version, str) or not raw_version.strip():
            raise KBError(
                "Invalid local schema-v2 manifest: "
                "kb_version or build_id is required"
            )
        version = raw_version.strip()

        duckdb_entry = manifest.get("duckdb")
        if not isinstance(duckdb_entry, dict):
            raise KBError("Invalid local schema-v2 manifest: duckdb object is required")
        filename = duckdb_entry.get("filename")
        if isinstance(filename, str) and filename.strip():
            candidate = Path(filename.strip()).expanduser()
            if candidate.is_absolute():
                return version, candidate
            return version, (manifest_path.parent / candidate).resolve()
        return version, self._kb_duckdb_path(version)

    def verify(self) -> bool:
        try:
            with self._catalog_lock(reading=True):
                return self._verify()
        except (KBError, OSError) as exc:
            LOGGER.warning("verify: could not inspect the local catalog: %s", exc)
            return False

    def _verify(self) -> bool:
        mp = self._local_manifest_path()
        try:
            raw = self._read_json(
                mp, MAX_MANIFEST_BYTES + MAX_LOCAL_METADATA_BYTES, "Local KB manifest"
            )
        except FileNotFoundError:
            LOGGER.warning("verify: no local manifest")
            return False
        except (KBError, OSError) as e:
            LOGGER.warning("verify: invalid manifest: %s", e)
            return False

        if schema_major(raw.get("schema_version")) == SCHEMA_VERSION:
            try:
                local = self._read_local_v2(raw)
                assert local is not None
                if local.manifest.signature.algorithm == "disabled":
                    return False
                self._verify_cached_v2(local)
                self._validate_duckdb(local.database)
                return True
            except KBError as exc:
                LOGGER.warning("verify: schema-v2 verification failed: %s", exc)
                return False

        try:
            m = KBManifest.model_validate(raw)
        except ValidationError as e:
            LOGGER.warning("verify: invalid manifest: %s", e)
            return False

        db_path = self._kb_duckdb_path(m.kb_version)
        if not db_path.exists():
            LOGGER.warning("verify: KB file missing at %s", db_path)
            return False

        try:
            got = self._compute_sha256(db_path).lower()
            expected = m.duckdb_sha256.lower()
            if got != expected:
                LOGGER.warning(
                    "verify: SHA-256 mismatch (expected %s, got %s)", expected, got
                )
                return False
            return True
        except OSError as e:
            LOGGER.warning("verify: read error: %s", e)
            return False

    def request_build(
        self,
        ecosystem: str,
        package_name: str,
        symbols: list[str],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, Any]:
        base = self._resolve_api_base(api_base)
        key = self._resolve_api_key(api_key)
        endpoint = f"{base}/api/v1/aibom/kb/requests"
        payload = {
            "ecosystem": ecosystem,
            "package_name": package_name,
            "symbols": symbols,
        }
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                resp = client.post(
                    endpoint,
                    json=payload,
                    headers=self._api_headers(key, json_body=True),
                )
                data = self._api_response(resp, operation="KB build request")
        except httpx.HTTPError as e:
            LOGGER.error("request_build failed: %s", e)
            raise KBError(f"KB build request failed: {e}") from e
        if not isinstance(data, dict):
            raise KBError("Unexpected response from KB build API")
        return self._with_rate_limit(data, resp)

    def request_bulk(
        self,
        requests: list[dict[str, Any]],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, Any]:
        if not 1 <= len(requests) <= 20:
            raise KBError("Bulk requests require between 1 and 20 packages")
        total_symbols = sum(len(item.get("symbols", [])) for item in requests)
        if total_symbols > 200:
            raise KBError("Bulk requests support at most 200 symbols total")
        base = self._resolve_api_base(api_base)
        key = self._resolve_api_key(api_key)
        endpoint = f"{base}/api/v1/aibom/kb/requests/bulk"
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                resp = client.post(
                    endpoint,
                    json={"requests": requests},
                    headers=self._api_headers(key, json_body=True),
                )
                data = self._api_response(resp, operation="bulk KB build request")
        except httpx.HTTPError as exc:
            raise KBError(f"Bulk KB build request failed: {exc}") from exc
        if not isinstance(data, dict):
            raise KBError("Unexpected response from bulk KB build API")
        return self._with_rate_limit(data, resp)

    def _api_response(self, response: httpx.Response, *, operation: str) -> Any:
        try:
            data = response.json()
        except ValueError as exc:
            raise KBError(f"{operation} returned invalid JSON") from exc
        if response.is_error:
            if isinstance(data, dict):
                detail = (
                    data.get("message") or data.get("error") or response.reason_phrase
                )
            else:
                detail = response.reason_phrase
            retry_after = response.headers.get("retry-after")
            suffix = f" Retry after {retry_after} seconds." if retry_after else ""
            raise KBError(
                f"{operation} failed ({response.status_code}): {detail}.{suffix}"
            )
        return data

    def _with_rate_limit(
        self,
        data: dict[str, Any],
        response: httpx.Response,
    ) -> dict[str, Any]:
        result = dict(data)
        result["rate_limit"] = {
            "limit": response.headers.get("x-ratelimit-limit", ""),
            "remaining": response.headers.get("x-ratelimit-remaining", ""),
            "reset": response.headers.get("x-ratelimit-reset", ""),
        }
        return result

    def request_status(
        self,
        request_id: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, Any]:
        base = self._resolve_api_base(api_base)
        key = self._resolve_api_key(api_key)
        endpoint = f"{base}/api/v1/aibom/kb/requests/{request_id}"
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                resp = client.get(endpoint, headers=self._api_headers(key))
                data = self._api_response(resp, operation="KB request status")
        except httpx.HTTPError as e:
            LOGGER.error("request_status failed: %s", e)
            raise KBError(f"KB request status failed: {e}") from e
        if not isinstance(data, dict):
            raise KBError("Unexpected response from KB status API")
        return data

    def list_requests(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise KBError("Request list limit must be between 1 and 100")
        base = self._resolve_api_base(api_base)
        key = self._resolve_api_key(api_key)
        endpoint = f"{base}/api/v1/aibom/kb/requests"
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                resp = client.get(
                    endpoint,
                    headers=self._api_headers(key),
                    params={"limit": limit},
                )
                data = self._api_response(resp, operation="KB request list")
        except httpx.HTTPError as e:
            LOGGER.error("list_requests failed: %s", e)
            raise KBError(f"KB list requests failed: {e}") from e

        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for k in ("requests", "items", "data", "results"):
                inner = data.get(k)
                if isinstance(inner, list):
                    return [x for x in inner if isinstance(x, dict)]
            return []
        raise KBError("Unexpected response shape from KB list API")
