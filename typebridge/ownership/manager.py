"""Server-side apply style field ownership over canonical paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from ..conversion import ConversionEngine
from ..errors import Conflict
from ..model import (
    OwnerEntry,
    deep_copy,
    delete_pointer,
    flatten_fields,
    set_pointer,
    utcnow,
    validate_manager,
)
from ..registry import RegistrySnapshot


@dataclass(slots=True, frozen=True)
class FieldConflict:
    path: str
    owner: str
    requested_value: Any
    current_value: Any

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.path,
            "manager": self.owner,
            "requested": deep_copy(self.requested_value),
            "current": deep_copy(self.current_value),
        }


@dataclass(slots=True, frozen=True)
class ApplyDecision:
    object: dict[str, Any]
    owners: tuple[OwnerEntry, ...]
    changed_fields: frozenset[str]
    removed_fields: frozenset[str]
    forced_from: tuple[str, ...]


class OwnershipManager:
    def __init__(self, converter: ConversionEngine) -> None:
        self.converter = converter

    def apply(
        self,
        *,
        current_canonical: Mapping[str, Any] | None,
        desired_external: Mapping[str, Any],
        owners: Sequence[OwnerEntry],
        manager: str,
        api_version: str,
        snapshot: RegistrySnapshot,
        force: bool,
    ) -> ApplyDecision:
        validate_manager(manager)
        desired_canonical, _warnings = self.converter.canonicalize(desired_external, api_version, snapshot)
        desired_fields = self._apply_field_set(desired_canonical)
        current = deep_copy(current_canonical or {"metadata": {}, "spec": {}, "status": {}, "_unknown": {}})
        current_fields = flatten_fields(current)
        owner_map = {entry.manager: entry for entry in owners}
        previous = owner_map.get(manager)
        previously_owned = frozenset() if previous is None else previous.canonical_fields
        conflicts: list[FieldConflict] = []
        missing = object()
        for path, requested in desired_fields.items():
            current_value = current_fields.get(path, missing)
            if current_value == requested:
                continue
            for entry in owners:
                if entry.manager != manager and self._claims(entry.canonical_fields, path):
                    conflicts.append(
                        FieldConflict(
                            path,
                            entry.manager,
                            requested,
                            None if current_value is missing else current_value,
                        )
                    )
        if conflicts and not force:
            raise Conflict(
                "apply conflicts with fields owned by another manager",
                manager=manager,
                conflicts=[item.as_dict() for item in conflicts],
            )

        result = deep_copy(current)
        changed: set[str] = set()
        parked = self.converter._unrepresentable_view(current)
        definition = snapshot.version(api_version)
        for path, requested in desired_fields.items():
            if current_fields.get(path, missing) == requested:
                continue
            # A parked value cannot be overwritten by its own lossy
            # projection.  Only a genuinely different representable value
            # resolves the fallback; otherwise the authoritative value stays.
            if path in parked:
                projected = self.converter._normalize_from_canonical(
                    path, parked[path], definition.name
                )
                requested_external = self.converter._normalize_from_canonical(
                    path, requested, definition.name
                )
                if requested_external == projected:
                    continue
                if self.converter._is_renderable(path, requested, definition.name):
                    result.setdefault("_unrepresentable", {}).pop(path, None)
            self._write_canonical(result, path, requested)
            changed.add(path)

        # SSA only removes fields this manager previously owned AND that the
        # requesting version can actually see.  Sidecar state from other
        # versions is invisible here, so an apply can never erase it.
        visible = self._visible_canonical_paths(api_version, snapshot)
        removed: set[str] = set()
        for path in previously_owned - desired_fields.keys():
            if not self._path_visible(path, visible):
                continue
            if not any(entry.manager != manager and self._claims(entry.canonical_fields, path) for entry in owners):
                if self._remove_canonical(result, path):
                    removed.add(path)

        forced_from: set[str] = set()
        updated_owners: list[OwnerEntry] = []
        claimed = frozenset(desired_fields)
        for entry in owners:
            if entry.manager == manager:
                continue
            fields = entry.canonical_fields
            if force:
                retained = frozenset(path for path in fields if not any(self._paths_overlap(path, won) for won in claimed))
                if retained != fields:
                    forced_from.add(entry.manager)
                fields = retained
            if fields:
                updated_owners.append(
                    OwnerEntry(
                        manager=entry.manager,
                        operation=entry.operation,
                        canonical_fields=fields,
                        api_version=entry.api_version,
                        updated_at=entry.updated_at,
                    )
                )
        updated_owners.append(
            OwnerEntry(
                manager=manager,
                operation="Apply",
                canonical_fields=claimed,
                api_version=api_version,
                updated_at=utcnow(),
            )
        )
        updated_owners.sort(key=lambda item: item.manager)
        return ApplyDecision(
            object=result,
            owners=tuple(updated_owners),
            changed_fields=frozenset(changed),
            removed_fields=frozenset(removed),
            forced_from=tuple(sorted(forced_from)),
        )

    def update(
        self,
        *,
        canonical: Mapping[str, Any],
        owners: Sequence[OwnerEntry],
        manager: str | None,
        api_version: str,
    ) -> tuple[OwnerEntry, ...]:
        if manager is None:
            return tuple(owners)
        validate_manager(manager)
        paths = frozenset(flatten_fields(canonical))
        result = [entry for entry in owners if entry.manager != manager]
        result.append(
            OwnerEntry(
                manager=manager,
                operation="Update",
                canonical_fields=paths,
                api_version=api_version,
                updated_at=utcnow(),
            )
        )
        return tuple(sorted(result, key=lambda item: item.manager))

    def replace_owned(
        self,
        *,
        explicit_paths: frozenset[str],
        merged_canonical: Mapping[str, Any],
        owners: Sequence[OwnerEntry],
        manager: str | None,
        api_version: str,
    ) -> tuple[OwnerEntry, ...]:
        """Record ownership for a whole-object replace from a lossy version.

        Only fields the request explicitly wrote are claimed.  Defaulted
        fields and invisible sidecar state stay with their existing owners so
        a server default can never masquerade as a user write.  A value parked
        as unrenderable is not claimable through its lossy projection either.
        """
        if manager is None:
            return tuple(owners)
        validate_manager(manager)
        present = self._content_leaves(merged_canonical)
        parked = set(merged_canonical.get("_unrepresentable", {}).keys())
        claimed_paths = {
            path
            for path in explicit_paths
            if path in present and path not in parked
        }
        result = [entry for entry in owners if entry.manager != manager]
        if claimed_paths:
            result.append(
                OwnerEntry(
                    manager=manager,
                    operation="Update",
                    canonical_fields=frozenset(claimed_paths),
                    api_version=api_version,
                    updated_at=utcnow(),
                )
            )
        return tuple(sorted(result, key=lambda item: item.manager))

    def claim_explicit(
        self,
        *,
        explicit_paths: frozenset[str],
        canonical: Mapping[str, Any],
        manager: str,
        api_version: str,
    ) -> OwnerEntry:
        """Build the owner entry for a create/apply, excluding bookkeeping."""
        validate_manager(manager)
        present = self._content_leaves(canonical)
        parked = set(canonical.get("_unrepresentable", {}).keys())
        claimed = frozenset(path for path in explicit_paths if path in present and path not in parked)
        return OwnerEntry(
            manager=manager,
            operation="Update",
            canonical_fields=claimed,
            api_version=api_version,
            updated_at=utcnow(),
        )

    @staticmethod
    def _content_leaves(canonical: Mapping[str, Any]) -> frozenset[str]:
        leaves: set[str] = set()
        for root in ("metadata", "spec", "status"):
            if root in canonical:
                leaves.update(flatten_fields(canonical[root], (root,)))
        for origin_version, fields in canonical.get("_unknown", {}).items():
            for pointer in fields:
                leaves.add(f"/_unknown/{origin_version}{pointer}")
        for pointer in canonical.get("_unrepresentable", {}):
            leaves.add(pointer)
        return frozenset(leaves)

    def migrate_paths(
        self,
        owners: Sequence[OwnerEntry],
        *,
        target_version: str,
        snapshot: RegistrySnapshot,
    ) -> tuple[OwnerEntry, ...]:
        result: list[OwnerEntry] = []
        for entry in owners:
            result.append(
                OwnerEntry(
                    manager=entry.manager,
                    operation=entry.operation,
                    canonical_fields=entry.canonical_fields,
                    api_version=target_version,
                    updated_at=entry.updated_at,
                )
            )
        return tuple(result)

    def render(
        self,
        owners: Sequence[OwnerEntry],
        *,
        api_version: str,
        snapshot: RegistrySnapshot,
    ) -> list[dict[str, Any]]:
        rendered: list[dict[str, Any]] = []
        for entry in owners:
            fields, warnings = self.converter.canonical_to_external_paths(
                entry.canonical_fields, api_version, snapshot
            )
            item = entry.as_dict(fields)
            if warnings:
                item["conversionWarnings"] = list(warnings)
            rendered.append(item)
        return rendered

    @staticmethod
    def _apply_field_set(canonical: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for root in ("metadata", "spec", "status"):
            if root in canonical:
                result.update(flatten_fields(canonical[root], (root,)))
        # Only populated sidecar entries are apply intent.  An empty unknown
        # bucket is structural scaffolding; writing it would erase sidecar
        # state belonging to other versions that this client cannot see.
        for origin_version, fields in canonical.get("_unknown", {}).items():
            for pointer, value in fields.items():
                result[f"/_unknown/{origin_version}{pointer}"] = value
        return result

    def _visible_canonical_paths(self, api_version: str, snapshot: RegistrySnapshot) -> frozenset[str]:
        definition = snapshot.version(api_version)
        roots = {rule.canonical for rule in definition.fields}
        # This version's own unknown extensions are addressable by its clients.
        roots.add(f"/_unknown/{api_version}")
        return frozenset(roots)

    @classmethod
    def _path_visible(cls, path: str, visible_roots: frozenset[str]) -> bool:
        if any(path == root or path.startswith(root + "/") for root in visible_roots):
            return True
        # Another version's sidecar entry (or a parked unrepresentable value)
        # is never visible to a client of this version.
        if path.startswith("/_unknown/") or path.startswith("/_unrepresentable/"):
            return False
        return False

    @staticmethod
    def _write_canonical(hub: MutableMapping[str, Any], path: str, value: Any) -> None:
        """Route an internal canonical path to the hub subtree that owns it."""
        if path.startswith("/_unknown/"):
            remainder = path[len("/_unknown/") :]
            origin, _, pointer = remainder.partition("/")
            hub.setdefault("_unknown", {}).setdefault(origin, {})["/" + pointer] = deep_copy(value)
            return
        if path.startswith("/_unrepresentable/"):
            hub.setdefault("_unrepresentable", {})[path] = deep_copy(value)
            return
        set_pointer(hub, path, value)

    @staticmethod
    def _remove_canonical(hub: MutableMapping[str, Any], path: str) -> bool:
        if path.startswith("/_unknown/"):
            remainder = path[len("/_unknown/") :]
            origin, _, pointer = remainder.partition("/")
            bucket = hub.get("_unknown", {}).get(origin)
            if isinstance(bucket, MutableMapping) and ("/" + pointer) in bucket:
                del bucket["/" + pointer]
                if not bucket:
                    del hub["_unknown"][origin]
                return True
            return False
        if path.startswith("/_unrepresentable/"):
            bucket = hub.get("_unrepresentable", {})
            if path in bucket:
                del bucket[path]
                return True
            return False
        return delete_pointer(hub, path)

    @classmethod
    def _claims(cls, fields: Iterable[str], path: str) -> bool:
        return any(cls._paths_overlap(field, path) for field in fields)

    @staticmethod
    def _paths_overlap(left: str, right: str) -> bool:
        return left == right or left.startswith(right + "/") or right.startswith(left + "/")
