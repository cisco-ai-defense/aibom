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

"""Tests for choosing the catalog version of each SDK a scan matches."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from aibom.sdk_version_resolver import (
    SOURCE_FALLBACK,
    SOURCE_LOCKFILE,
    SOURCE_PIN,
    SOURCE_PYPROJECT,
    detect_requested_versions,
    parse_pins,
    pin_requests,
    resolve_sdk_versions,
    sort_versions,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestParsePins:
    def test_parses_and_normalizes_package_names(self):
        assert parse_pins(["Demo_SDK=1.2.0", "other.pkg==0.3"]) == {
            "demo-sdk": "1.2.0",
            "other-pkg": "0.3",
        }

    def test_repeating_the_same_pin_is_allowed(self):
        assert parse_pins(["demo-sdk=1.0", "demo_sdk=1.0"]) == {"demo-sdk": "1.0"}

    @pytest.mark.parametrize(
        "value",
        ["demo-sdk", "demo-sdk=", "=1.0", "demo sdk=1.0", "demo-sdk=not a version"],
    )
    def test_rejects_malformed_values(self, value):
        with pytest.raises(ValueError, match="SDK version pin"):
            parse_pins([value])

    def test_rejects_conflicting_versions(self):
        with pytest.raises(ValueError, match="conflicting SDK version pins"):
            parse_pins(["demo-sdk=1.0", "demo_sdk=2.0"])


class TestDetectRequestedVersions:
    def test_reads_each_dependency_file_kind(self, tmp_path):
        files = [
            _write(
                tmp_path / "poetry.lock",
                '[[package]]\nname = "lock-sdk"\nversion = "1.4.0"\n',
            ),
            _write(tmp_path / "requirements.txt", "req-sdk==2.1.0\n"),
            _write(
                tmp_path / "pyproject.toml",
                '[project]\nname = "app"\ndependencies = ["py-sdk==3.0.1"]\n',
            ),
        ]
        requested = detect_requested_versions(files)
        assert {k: (v.version, v.source) for k, v in requested.items()} == {
            "lock-sdk": ("1.4.0", SOURCE_LOCKFILE),
            "req-sdk": ("2.1.0", SOURCE_LOCKFILE),
            "py-sdk": ("3.0.1", SOURCE_PYPROJECT),
        }

    def test_lock_file_wins_over_requirements_and_pyproject(self, tmp_path):
        files = [
            _write(
                tmp_path / "pyproject.toml",
                '[tool.poetry.dependencies]\ndemo-sdk = "1.0.0"\n',
            ),
            _write(tmp_path / "requirements.txt", "demo-sdk==1.1.0\n"),
            _write(
                tmp_path / "uv.lock",
                '[[package]]\nname = "demo-sdk"\nversion = "1.2.0"\n',
            ),
        ]
        requested = detect_requested_versions(files)
        assert requested["demo-sdk"].version == "1.2.0"
        assert requested["demo-sdk"].source == SOURCE_LOCKFILE
        assert requested["demo-sdk"].origin.endswith("uv.lock")

    def test_requirements_win_over_pyproject(self, tmp_path):
        files = [
            _write(tmp_path / "requirements.txt", "demo-sdk==1.1.0\n"),
            _write(
                tmp_path / "pyproject.toml",
                '[tool.poetry.dependencies]\ndemo-sdk = "1.0.0"\n',
            ),
        ]
        assert detect_requested_versions(files)["demo-sdk"].version == "1.1.0"

    def test_reads_every_pyproject_dependency_table(self, tmp_path):
        pyproject = _write(
            tmp_path / "pyproject.toml",
            "[project]\n"
            'name = "app"\n'
            "dependencies = [\"a-sdk[extra]==1.0.0 ; python_version >= '3.11'\"]\n"
            "[project.optional-dependencies]\n"
            'docs = ["b-sdk===2.0.0"]\n'
            "[dependency-groups]\n"
            'dev = ["c-sdk==3.0.0", {include-group = "docs"}]\n'
            "[tool.uv]\n"
            'dev-dependencies = ["d-sdk==4.0.0"]\n'
            "[tool.poetry.dependencies]\n"
            'python = "3.12.1"\n'
            'e-sdk = "5.0.0"\n'
            'f-sdk = {version = "==6.0.0", extras = ["x"]}\n'
            'g-sdk = "^7.0"\n'
            "[tool.poetry.group.test.dependencies]\n"
            'h-sdk = "8.0.0"\n',
        )
        requested = detect_requested_versions([pyproject])
        assert {k: v.version for k, v in requested.items()} == {
            "a-sdk": "1.0.0",
            "b-sdk": "2.0.0",
            "c-sdk": "3.0.0",
            "d-sdk": "4.0.0",
            "e-sdk": "5.0.0",
            "f-sdk": "6.0.0",
            "h-sdk": "8.0.0",
        }
        assert {v.source for v in requested.values()} == {SOURCE_PYPROJECT}

    def test_reads_hashed_requirements_and_includes(self, tmp_path):
        _write(tmp_path / "base.txt", "included-sdk==0.4.0  # pinned\n")
        requirements = _write(
            tmp_path / "requirements.txt",
            "-r base.txt\n"
            "--index-url https://example.invalid/simple\n"
            "hashed-sdk==1.2.3 \\\n"
            "    --hash=sha256:00\n"
            "inline-sdk==2.0.0 --hash=sha256:11\n"
            "-e ./local\n",
        )
        requested = detect_requested_versions([requirements])
        assert {k: v.version for k, v in requested.items()} == {
            "included-sdk": "0.4.0",
            "hashed-sdk": "1.2.3",
            "inline-sdk": "2.0.0",
        }

    def test_ignores_unreadable_toml(self, tmp_path):
        files = [
            _write(tmp_path / "pyproject.toml", "[project\n"),
            _write(tmp_path / "poetry.lock", "not = [toml\n"),
        ]
        assert detect_requested_versions(files) == {}

    def test_ignores_ranges_wildcards_and_other_files(self, tmp_path):
        files = [
            _write(
                tmp_path / "requirements.txt",
                "range-sdk>=1.0\nwild-sdk==0.2.*\ncaret-sdk~=1.2\n",
            ),
            _write(tmp_path / "package.json", '{"dependencies": {"x": "1.0.0"}}'),
        ]
        assert detect_requested_versions(files) == {}

    def test_conflicting_files_of_one_kind_use_the_newest_and_warn(
        self, tmp_path, caplog
    ):
        files = [
            _write(tmp_path / "a" / "requirements.txt", "demo-sdk==1.10.0\n"),
            _write(tmp_path / "b" / "requirements.txt", "demo-sdk==1.9.0\n"),
        ]
        with caplog.at_level(logging.WARNING):
            requested = detect_requested_versions(files)
        assert requested["demo-sdk"].version == "1.10.0"
        assert "different versions of demo-sdk (1.9.0, 1.10.0)" in caplog.text
        assert "--sdk-version-pin demo-sdk=<version>" in caplog.text


class TestResolveSdkVersions:
    available = {"demo_sdk": ["1.0.0", "1.2.0", "2.0.0"], "other": ["0.1"]}
    packages = {"demo-sdk": {"demo_sdk"}}

    def _requested(self, version: str, source: str = SOURCE_LOCKFILE):
        if source == SOURCE_PIN:
            return pin_requests({"demo-sdk": version})
        files_rank = {SOURCE_LOCKFILE: 1, SOURCE_PYPROJECT: 3}[source]
        from aibom.sdk_version_resolver import RequestedVersion

        return {
            "demo-sdk": RequestedVersion(
                package="demo-sdk",
                version=version,
                source=source,
                origin="requirements.txt",
                rank=files_rank,
            )
        }

    def test_no_request_uses_the_newest_version_without_a_source(self):
        choices = resolve_sdk_versions(self.available, {}, {}, kb_label="kb")
        assert choices["demo_sdk"].kb_version == "2.0.0"
        assert choices["demo_sdk"].source is None
        assert choices["demo_sdk"].sdk_version is None
        assert choices["other"].kb_version == "0.1"

    def test_exact_request_keeps_its_source(self):
        choices = resolve_sdk_versions(
            self.available, self.packages, self._requested("1.2.0"), kb_label="kb"
        )
        assert choices["demo_sdk"].kb_version == "1.2.0"
        assert choices["demo_sdk"].sdk_version == "1.2.0"
        assert choices["demo_sdk"].source == SOURCE_LOCKFILE
        assert choices["other"].source is None

    def test_equal_versions_spelled_differently_are_exact(self):
        choices = resolve_sdk_versions(
            self.available, self.packages, self._requested("1.2"), kb_label="kb"
        )
        assert choices["demo_sdk"].kb_version == "1.2.0"
        assert choices["demo_sdk"].sdk_version == "1.2"
        assert choices["demo_sdk"].source == SOURCE_LOCKFILE

    def test_missing_version_falls_back_to_the_nearest_prior_and_warns(self, caplog):
        with caplog.at_level(logging.WARNING):
            choices = resolve_sdk_versions(
                self.available,
                self.packages,
                self._requested("1.9.5"),
                kb_label="2026.12.1",
            )
        choice = choices["demo_sdk"]
        assert choice.kb_version == "1.2.0"
        assert choice.sdk_version == "1.9.5"
        assert choice.source == SOURCE_FALLBACK
        assert "Knowledge base 2026.12.1 has no demo_sdk 1.9.5 catalog" in caplog.text
        assert "matching against demo_sdk 1.2.0 instead" in caplog.text

    def test_request_older_than_every_version_uses_the_oldest(self):
        choices = resolve_sdk_versions(
            self.available, self.packages, self._requested("0.5"), kb_label="kb"
        )
        assert choices["demo_sdk"].kb_version == "1.0.0"
        assert choices["demo_sdk"].source == SOURCE_FALLBACK

    def test_framework_name_matches_the_package_without_sdk_catalog(self):
        requested = pin_requests({"demo-sdk": "1.0.0"})
        choices = resolve_sdk_versions(self.available, {}, requested, kb_label="kb")
        assert choices["demo_sdk"].kb_version == "1.0.0"
        assert choices["demo_sdk"].source == SOURCE_PIN

    def test_pin_wins_over_a_detected_version(self):
        requested = self._requested("2.0.0")
        requested.update(pin_requests({"demo-sdk": "1.0.0"}))
        choices = resolve_sdk_versions(
            self.available, self.packages, requested, kb_label="kb"
        )
        assert choices["demo_sdk"].kb_version == "1.0.0"
        assert choices["demo_sdk"].source == SOURCE_PIN

    def test_unmatched_pin_warns(self, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_sdk_versions(
                self.available,
                self.packages,
                pin_requests({"absent-sdk": "1.0"}),
                kb_label="kb",
            )
        assert "--sdk-version-pin absent-sdk=1.0 matches no SDK" in caplog.text


def test_sort_versions_orders_numerically():
    assert sort_versions(["0.10.0", "0.9.1", "0.9.1.post1", "1.0rc1"]) == [
        "0.9.1",
        "0.9.1.post1",
        "0.10.0",
        "1.0rc1",
    ]
