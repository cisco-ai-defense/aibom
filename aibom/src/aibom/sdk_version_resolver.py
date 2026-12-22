# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0

"""Choose which SDK version of a multi-version knowledge base a scan matches.

A schema-v2 knowledge base can carry more than one version of an SDK. A scan
matches every SDK against one of its catalog versions:

* the version the project requests: an exact pin from ``--sdk-version-pin``, a
  lock file (``poetry.lock``, ``uv.lock``), a ``==`` pin in ``requirements.txt``,
  or a ``==`` pin in ``pyproject.toml``, in that order of precedence;
* when the knowledge base does not carry that version, the nearest earlier
  version it does carry, with a warning;
* when the project requests no exact version, the newest catalog version.

``sdk_version_source`` records where a component's ``sdk_version`` came from:
``pin``, ``lockfile`` (lock files and pinned ``requirements.txt``), ``pyproject``,
or ``fallback`` when the knowledge base did not carry the requested version.
"""

from __future__ import annotations

import logging
import re
import tomllib
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

LOGGER = logging.getLogger(__name__)

SOURCE_PIN = "pin"
SOURCE_LOCKFILE = "lockfile"
SOURCE_PYPROJECT = "pyproject"
SOURCE_FALLBACK = "fallback"

# Detected versions, highest precedence first. Lower rank wins.
_LOCK_FILES = frozenset({"poetry.lock", "uv.lock"})
_RANK_PIN = 0
_RANK_LOCK = 1
_RANK_REQUIREMENTS = 2
_RANK_PYPROJECT = 3

_REQUIREMENTS_INCLUDE = re.compile(r"^(?:-r|--requirement)(?:\s+|=)(.+)$")
_PACKAGE_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


@dataclass(frozen=True)
class RequestedVersion:
    """An exact SDK version the project asks for."""

    package: str
    version: str
    source: str
    origin: str
    rank: int


@dataclass(frozen=True)
class SDKVersionChoice:
    """The catalog version a scan matches one SDK framework against."""

    framework: str
    kb_version: str
    requested: RequestedVersion | None = None
    source: str | None = None

    @property
    def sdk_version(self) -> str | None:
        """The project's SDK version, or ``None`` when it requests none."""

        return self.requested.version if self.requested is not None else None


def canonical_package(name: str) -> str:
    """Normalize a package name the PEP 503 way."""

    return canonicalize_name(name.strip())


def _parsed(version: str) -> Version | None:
    try:
        return Version(version)
    except InvalidVersion:
        return None


def version_sort_key(version: str) -> tuple[int, Version, str]:
    """Order versions oldest first; unparseable versions sort before all others."""

    parsed = _parsed(version)
    if parsed is None:
        return 0, Version("0"), version
    return 1, parsed, version


def sort_versions(versions: Iterable[str]) -> list[str]:
    return sorted(set(versions), key=version_sort_key)


def pin_requests(pins: Mapping[str, str]) -> dict[str, RequestedVersion]:
    """Turn parsed ``--sdk-version-pin`` values into requested versions."""

    return {
        canonical_package(package): RequestedVersion(
            package=canonical_package(package),
            version=version,
            source=SOURCE_PIN,
            origin="--sdk-version-pin",
            rank=_RANK_PIN,
        )
        for package, version in pins.items()
    }


def parse_pins(values: Iterable[str]) -> dict[str, str]:
    """Parse ``--sdk-version-pin`` values of the form ``<package>=<version>``.

    Returns normalized package name -> version. ``<package>==<version>`` is
    accepted too. Raises ``ValueError`` for a malformed value or two different
    versions of the same package.
    """

    pins: dict[str, str] = {}
    for raw in values:
        text = raw.strip()
        name, separator, version = text.partition("=")
        if version.startswith("="):
            version = version[1:]
        name = name.strip()
        version = version.strip()
        if not separator or not name or not version:
            raise ValueError(
                f"invalid SDK version pin {raw!r}; expected <package>=<version>"
            )
        if not _PACKAGE_NAME.match(name):
            raise ValueError(f"invalid package name in SDK version pin {raw!r}")
        if _parsed(version) is None:
            raise ValueError(f"invalid version in SDK version pin {raw!r}")
        package = canonical_package(name)
        previous = pins.get(package)
        if previous is not None and previous != version:
            raise ValueError(
                f"conflicting SDK version pins for {package}: "
                f"{previous} and {version}"
            )
        pins[package] = version
    return pins


def _exact_requirement(text: str) -> tuple[str, str] | None:
    """Return ``(package, version)`` for a PEP 508 requirement pinned with ``==``."""

    try:
        requirement = Requirement(text)
    except InvalidRequirement:
        return None
    specifiers = list(requirement.specifier)
    if len(specifiers) != 1 or specifiers[0].operator not in ("==", "==="):
        return None
    version = specifiers[0].version
    # A wildcard such as ``==0.2.*`` is a range, not an exact version.
    if version.endswith(".*") or _parsed(version) is None:
        return None
    return requirement.name, version


def _poetry_exact(value: object) -> str | None:
    """Return the exact version of a Poetry dependency constraint, if any."""

    if isinstance(value, dict):
        value = value.get("version")
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.startswith("=="):
        text = text[2:].strip()
    elif not text or text[0] in "<>=!~^*":
        return None
    return text if _parsed(text) is not None else None


def _requirements_lines(path: Path, visited: set[Path]) -> Iterable[str]:
    """Yield the requirement lines of a requirements file and its ``-r`` includes."""

    resolved = path.resolve()
    if resolved in visited:
        return
    visited.add(resolved)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    logical = text.replace("\\\n", " ")
    for raw in logical.splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        include = _REQUIREMENTS_INCLUDE.match(line)
        if include is not None:
            yield from _requirements_lines(
                path.parent / include.group(1).strip(), visited
            )
            continue
        if line.startswith("-"):
            continue
        # Per-requirement options such as ``--hash=...`` follow the requirement.
        yield line.split(" --", 1)[0].strip()


def _pyproject_requirements(data: dict) -> tuple[list[str], dict[str, object]]:
    """Return PEP 508 strings and Poetry constraints declared in pyproject data."""

    strings: list[str] = []
    project = data.get("project")
    if isinstance(project, dict):
        dependencies = project.get("dependencies")
        if isinstance(dependencies, list):
            strings.extend(dependencies)
        optional = project.get("optional-dependencies")
        if isinstance(optional, dict):
            for group in optional.values():
                if isinstance(group, list):
                    strings.extend(group)
    groups = data.get("dependency-groups")
    if isinstance(groups, dict):
        for group in groups.values():
            if isinstance(group, list):
                strings.extend(group)
    tool = data.get("tool")
    tool = tool if isinstance(tool, dict) else {}
    uv = tool.get("uv")
    if isinstance(uv, dict) and isinstance(uv.get("dev-dependencies"), list):
        strings.extend(uv["dev-dependencies"])
    poetry_constraints: dict[str, object] = {}
    poetry = tool.get("poetry")
    if isinstance(poetry, dict):
        tables = [poetry.get("dependencies"), poetry.get("dev-dependencies")]
        poetry_groups = poetry.get("group")
        if isinstance(poetry_groups, dict):
            tables.extend(
                group.get("dependencies")
                for group in poetry_groups.values()
                if isinstance(group, dict)
            )
        for table in tables:
            if not isinstance(table, dict):
                continue
            for name, constraint in table.items():
                if str(name).lower() != "python":
                    poetry_constraints.setdefault(str(name), constraint)
    return [item for item in strings if isinstance(item, str)], poetry_constraints


def _file_requests(path: Path) -> list[RequestedVersion]:
    name = path.name.lower()
    pairs: list[tuple[str, str]] = []
    if name in _LOCK_FILES:
        source, rank = SOURCE_LOCKFILE, _RANK_LOCK
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            return []
        packages = data.get("package")
        for package in packages if isinstance(packages, list) else []:
            if not isinstance(package, dict):
                continue
            package_name = package.get("name")
            version = package.get("version")
            if (
                isinstance(package_name, str)
                and isinstance(version, str)
                and _parsed(version) is not None
            ):
                pairs.append((package_name, version))
    elif name == "requirements.txt":
        source, rank = SOURCE_LOCKFILE, _RANK_REQUIREMENTS
        for line in _requirements_lines(path, set()):
            exact = _exact_requirement(line)
            if exact is not None:
                pairs.append(exact)
    elif name == "pyproject.toml":
        source, rank = SOURCE_PYPROJECT, _RANK_PYPROJECT
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            return []
        strings, poetry_constraints = _pyproject_requirements(data)
        for text in strings:
            exact = _exact_requirement(text)
            if exact is not None:
                pairs.append(exact)
        for package_name, constraint in poetry_constraints.items():
            version = _poetry_exact(constraint)
            if version is not None:
                pairs.append((package_name, version))
    else:
        return []
    return [
        RequestedVersion(
            package=canonical_package(package_name),
            version=version,
            source=source,
            origin=str(path),
            rank=rank,
        )
        for package_name, version in pairs
    ]


def detect_requested_versions(
    paths: Iterable[Path],
) -> dict[str, RequestedVersion]:
    """Return the exact SDK version each package requests in the given files.

    A lock file wins over ``requirements.txt``, which wins over
    ``pyproject.toml``. When files of the same kind disagree, the newest
    version wins and a warning suggests ``--sdk-version-pin``.
    """

    chosen: dict[str, RequestedVersion] = {}
    conflicts: dict[str, set[str]] = {}
    for path in paths:
        for request in _file_requests(path):
            current = chosen.get(request.package)
            if current is None or request.rank < current.rank:
                chosen[request.package] = request
                conflicts.pop(request.package, None)
                continue
            if request.rank > current.rank or request.version == current.version:
                continue
            conflicts.setdefault(request.package, {current.version}).add(
                request.version
            )
            if version_sort_key(request.version) > version_sort_key(current.version):
                chosen[request.package] = request
    for package, versions in sorted(conflicts.items()):
        LOGGER.warning(
            "Dependency files request different versions of %s (%s); using %s. "
            "Use --sdk-version-pin %s=<version> to choose one.",
            package,
            ", ".join(sort_versions(versions)),
            chosen[package].version,
            package,
        )
    return chosen


def _nearest_prior(requested: str, available: Sequence[str]) -> str:
    parsed = _parsed(requested)
    ordered = sort_versions(available)
    if parsed is None:
        return ordered[-1]
    comparable = [
        (version_parsed, version)
        for version in ordered
        if (version_parsed := _parsed(version)) is not None
    ]
    if not comparable:
        return ordered[-1]
    prior = [
        version for version_parsed, version in comparable if version_parsed <= parsed
    ]
    if prior:
        return prior[-1]
    return comparable[0][1]


def _exact_match(requested: str, available: Sequence[str]) -> str | None:
    if requested in available:
        return requested
    parsed = _parsed(requested)
    if parsed is None:
        return None
    for version in sort_versions(available):
        if _parsed(version) == parsed:
            return version
    return None


def resolve_sdk_versions(
    available: Mapping[str, Sequence[str]],
    package_frameworks: Mapping[str, Collection[str]],
    requested: Mapping[str, RequestedVersion],
    *,
    kb_label: str,
) -> dict[str, SDKVersionChoice]:
    """Choose the catalog version of every framework in ``available``.

    ``available`` maps each catalog framework to its versions.
    ``package_frameworks`` maps a normalized package name to the catalog
    frameworks it ships; a framework whose normalized name equals a requested
    package matches it too. A fallback is logged as a warning naming
    ``kb_label``, the requested version and the version used instead.
    """

    by_framework: dict[str, RequestedVersion] = {}
    for package, request in requested.items():
        frameworks = set(package_frameworks.get(package, ()))
        frameworks.update(
            framework
            for framework in available
            if canonical_package(framework) == package
        )
        frameworks.intersection_update(available)
        if not frameworks and request.source == SOURCE_PIN:
            LOGGER.warning(
                "--sdk-version-pin %s=%s matches no SDK in knowledge base %s",
                package,
                request.version,
                kb_label,
            )
        for framework in frameworks:
            current = by_framework.get(framework)
            if current is None or (request.rank, request.package) < (
                current.rank,
                current.package,
            ):
                by_framework[framework] = request

    choices: dict[str, SDKVersionChoice] = {}
    for framework, versions in sorted(available.items()):
        if not versions:
            continue
        request = by_framework.get(framework)
        if request is None:
            choices[framework] = SDKVersionChoice(
                framework=framework, kb_version=sort_versions(versions)[-1]
            )
            continue
        exact = _exact_match(request.version, versions)
        if exact is not None:
            choices[framework] = SDKVersionChoice(
                framework=framework,
                kb_version=exact,
                requested=request,
                source=request.source,
            )
            continue
        fallback = _nearest_prior(request.version, versions)
        LOGGER.warning(
            "Knowledge base %s has no %s %s catalog (requested by %s); "
            "matching against %s %s instead.",
            kb_label,
            framework,
            request.version,
            request.origin,
            framework,
            fallback,
        )
        choices[framework] = SDKVersionChoice(
            framework=framework,
            kb_version=fallback,
            requested=request,
            source=SOURCE_FALLBACK,
        )
    return choices
