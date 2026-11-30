"""Lossless version conversion through a canonical hub object."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Iterable, Mapping, MutableMapping

from ..errors import Invalid
from ..model import (
    ConversionReceipt,
    deep_copy,
    delete_pointer,
    digest_json,
    flatten_fields,
    get_pointer,
    set_pointer,
    strip_server_fields,
)
from ..registry import RegistrySnapshot, VersionDefinition


MISSING = object()

# Canonical paths whose value set is larger than what a lossy public version
# can render.  When a target version cannot represent the held value, the
# authoritative value is parked in a version-tagged fallback instead of being
# silently folded into the nearest representable one.
LOSSY_ENUM_PATHS: Mapping[str, Mapping[str, frozenset[Any]]] = {
    "/spec/exposure": {
        "v1": frozenset({"Public", "Private"}),
    },
}


@dataclass(slots=True, frozen=True)
class ProjectedObject:
    object: dict[str, Any]
    receipt: ConversionReceipt


class ConversionEngine:
    """Converts objects without treating a lossy public version as storage.

    A public version is first decoded into canonical paths.  Fields unknown to
    the source schema are carried in a sidecar keyed by their original version
    and JSON pointer.  A target projection consumes fields it understands and
    keeps the remainder in the sidecar, so a v1 client update cannot erase a
    v2-only strategy value.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._path_cache: dict[tuple[int, str, str], tuple[str, ...]] = {}

    def clear_revision(self, revision: int) -> None:
        with self._lock:
            keys = [key for key in self._path_cache if key[0] == revision]
            for key in keys:
                del self._path_cache[key]

    def plan(self, snapshot: RegistrySnapshot, source: str, target: str) -> tuple[str, ...]:
        key = (snapshot.revision, source, target)
        with self._lock:
            cached = self._path_cache.get(key)
            if cached is not None:
                return cached
        path = snapshot.plan(source, target)
        with self._lock:
            self._path_cache[key] = path
        return path

    def convert(
        self,
        body: Mapping[str, Any],
        source_version: str,
        target_version: str,
        snapshot: RegistrySnapshot,
    ) -> ProjectedObject:
        source = snapshot.version(source_version)
        target = snapshot.version(target_version)
        path = self.plan(snapshot, source_version, target_version)
        clean = strip_server_fields(body)
        hub, warnings = self.decode(clean, source)
        output, encode_warnings = self.encode(hub, target)
        receipt = ConversionReceipt(
            source_version=source_version,
            target_version=target_version,
            registry_revision=snapshot.revision,
            path=path,
            input_hash=digest_json(clean),
            output_hash=digest_json(output),
            warnings=tuple(warnings + encode_warnings),
        )
        return ProjectedObject(output, receipt)

    def canonicalize(
        self, body: Mapping[str, Any], version: str, snapshot: RegistrySnapshot
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        definition = snapshot.version(version)
        clean = strip_server_fields(body)
        hub, warnings = self.decode(clean, definition)
        return hub, tuple(warnings)

    def explicit_canonical_paths(
        self, body: Mapping[str, Any], version: str, snapshot: RegistrySnapshot
    ) -> frozenset[str]:
        """Canonical paths the client actually wrote.

        Server-filled defaults are excluded: a field counts only when the
        request body carried a value at its external path.  Unknown fields
        are reported at their version-tagged canonical sidecar paths so
        ownership can follow them as well.
        """
        definition = snapshot.version(version)
        clean = strip_server_fields(body)
        hub, _warnings = self.decode(clean, definition)
        result = set(hub.get("_explicit", ()))
        # Identity metadata is user-authored even though no FieldRule maps it.
        metadata = clean.get("metadata", {})
        if isinstance(metadata, Mapping):
            for meta_path in ("/metadata/name", "/metadata/namespace", "/metadata/labels", "/metadata/annotations"):
                if get_pointer(clean, meta_path, MISSING) is not MISSING:
                    result.add(meta_path)
        for origin_version, fields in hub.get("_unknown", {}).items():
            for pointer in fields:
                result.add(f"/_unknown/{origin_version}{pointer}")
        for pointer in hub.get("_unrepresentable", {}):
            result.add(pointer)
        return frozenset(result)

    def changed_external_paths(
        self,
        current_hub: Mapping[str, Any],
        incoming_hub: Mapping[str, Any],
        version: str,
        snapshot: RegistrySnapshot,
    ) -> frozenset[str]:
        """Canonical paths whose rendered value in ``version`` actually changed.

        A lossy client echoes fields it did not mean to modify.  An explicit
        field is only a real write when its incoming external projection
        differs from the projection of the currently held value.  Defaulted
        echoes and parked-enum projections therefore never claim ownership.
        """
        definition = snapshot.version(version)
        explicit = set(incoming_hub.get("_explicit", ()))
        parked = self._unrepresentable_view(current_hub)
        changed: set[str] = set()
        for rule in definition.fields:
            if rule.canonical not in explicit:
                continue
            incoming_value = get_pointer(incoming_hub, rule.canonical, MISSING)
            current_value = get_pointer(current_hub, rule.canonical, MISSING)
            if rule.canonical in parked:
                authoritative = parked[rule.canonical]
                current_external = self._normalize_from_canonical(
                    rule.canonical, authoritative, definition.name
                )
            elif current_value is MISSING:
                current_external = MISSING
            else:
                current_external = self._normalize_from_canonical(
                    rule.canonical, current_value, definition.name
                )
            incoming_external = (
                MISSING
                if incoming_value is MISSING
                else self._normalize_from_canonical(rule.canonical, incoming_value, definition.name)
            )
            if incoming_external != current_external:
                changed.add(rule.canonical)
        # Unknown extensions of this version are claimed whenever present.
        for origin_version, fields in incoming_hub.get("_unknown", {}).items():
            if origin_version == version:
                for pointer in fields:
                    changed.add(f"/_unknown/{origin_version}{pointer}")
        return frozenset(changed)

    def merge_replace(
        self,
        current_hub: Mapping[str, Any],
        incoming_hub: Mapping[str, Any],
        version: str,
        snapshot: RegistrySnapshot,
    ) -> dict[str, Any]:
        """Merge a whole-object replace from a possibly lossy version.

        Only fields the client explicitly wrote participate.  A field the
        client cannot see (a renamed field it omitted, a v2-only strategy, a
        parked enum) is carried over untouched rather than removed.  This
        version's own unknown extensions are replaced wholesale because its
        clients are authoritative for them; other versions' buckets survive.
        """
        definition = snapshot.version(version)
        merged = deep_copy(current_hub)
        incoming = deep_copy(incoming_hub)
        explicit = set(incoming.pop("_explicit", ()))
        current_parked = self._unrepresentable_view(merged)

        # 1. Only fields the client explicitly wrote participate in a replace
        #    from a lossy version.  A field the client cannot see (a renamed
        #    field it omitted, a v2-only strategy, a parked enum) is never
        #    removed just because the body did not mention it.
        for rule in definition.fields:
            if rule.canonical not in explicit:
                continue
            incoming_value = get_pointer(incoming, rule.canonical, MISSING)
            if rule.canonical in current_parked:
                # The held value is one this version cannot render, so the
                # external field only carries a lossy projection.  Echoing
                # that projection back is not an intentional change: compare
                # in the external value space where both sides are rendered
                # by this version.
                authoritative = current_parked[rule.canonical]
                projected_external = self._normalize_from_canonical(
                    rule.canonical, authoritative, definition.name
                )
                incoming_external = MISSING
                if incoming_value is not MISSING:
                    incoming_external = self._normalize_from_canonical(
                        rule.canonical, incoming_value, definition.name
                    )
                if incoming_external == projected_external:
                    continue
                # A genuinely different representable write resolves the
                # ambiguity and clears the parked fallback.
                if incoming_value is MISSING:
                    delete_pointer(merged, rule.canonical)
                    merged.setdefault("_unrepresentable", {}).pop(rule.canonical, None)
                else:
                    set_pointer(merged, rule.canonical, incoming_value)
                    if self._is_renderable(rule.canonical, incoming_value, definition.name):
                        merged.setdefault("_unrepresentable", {}).pop(rule.canonical, None)
                continue
            if incoming_value is MISSING:
                delete_pointer(merged, rule.canonical)
            else:
                set_pointer(merged, rule.canonical, incoming_value)
            if rule.canonical not in incoming.get("_unrepresentable", {}):
                merged.setdefault("_unrepresentable", {}).pop(rule.canonical, None)

        # 2. Unknown fields originating from *this* version are replaceable by
        #    the client: its body is authoritative for its own extensions.
        merged.setdefault("_unknown", {})[version] = deep_copy(
            incoming.get("_unknown", {}).get(version, {})
        )

        # 3. Unknown fields from other versions and canonical-only state are
        #    invisible to this client and therefore survive verbatim.
        for origin_version, fields in incoming.get("_unknown", {}).items():
            if origin_version == version:
                continue
            merged.setdefault("_unknown", {})[origin_version] = deep_copy(fields)

        # 4. Parked fallbacks the representation carried join the parked set.
        #    Parked values for fields the client explicitly wrote are kept
        #    because the rendered value cannot represent them.
        for pointer, value in incoming.get("_unrepresentable", {}).items():
            merged.setdefault("_unrepresentable", {})[pointer] = deep_copy(value)

        self._drop_empty_buckets(merged)
        merged["_explicit"] = sorted(explicit)
        return merged

    @staticmethod
    def _drop_empty_buckets(hub: MutableMapping[str, Any]) -> None:
        for bucket_name in ("_unknown", "_unrepresentable"):
            bucket = hub.get(bucket_name)
            if isinstance(bucket, MutableMapping):
                for origin in list(bucket):
                    child = bucket[origin]
                    if isinstance(child, MutableMapping) and not child:
                        del bucket[origin]
                if not bucket:
                    del hub[bucket_name]

    def project_canonical(
        self, hub: Mapping[str, Any], version: str, snapshot: RegistrySnapshot
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        definition = snapshot.version(version)
        result, warnings = self.encode(hub, definition)
        return result, tuple(warnings)

    def decode(self, source: Mapping[str, Any], definition: VersionDefinition) -> tuple[dict[str, Any], list[str]]:
        hub: dict[str, Any] = {"metadata": {}, "spec": {}, "status": {}, "_unknown": {}, "_unrepresentable": {}}
        warnings: list[str] = []
        consumed: set[str] = set()
        explicit: set[str] = set()
        for rule in definition.fields:
            value = get_pointer(source, rule.external, MISSING)
            if value is MISSING:
                if rule.required:
                    raise Invalid(
                        "required field is missing",
                        version=definition.name,
                        field=rule.external,
                    )
                if rule.has_default:
                    value = deep_copy(rule.default)
                    warnings.append(f"defaulted {rule.external}")
                else:
                    continue
            else:
                explicit.add(rule.canonical)
            value = self._normalize_to_canonical(rule.canonical, value, definition.name)
            set_pointer(hub, rule.canonical, value)
            consumed.add(rule.external)

        sidecar = get_pointer(source, definition.unknown_field_path, {})
        if sidecar is not None:
            if not isinstance(sidecar, Mapping):
                raise Invalid(
                    "unknown field sidecar must be an object",
                    version=definition.name,
                    path=definition.unknown_field_path,
                )
            for origin_version, fields in sidecar.items():
                if not isinstance(fields, Mapping):
                    raise Invalid("unknown field sidecar bucket must be an object", version=origin_version)
                if origin_version == "canonical":
                    for pointer, value in fields.items():
                        if not isinstance(pointer, str) or not pointer.startswith("/"):
                            raise Invalid("canonical sidecar key must be a JSON pointer", path=pointer)
                        set_pointer(hub, pointer, value)
                    continue
                if origin_version == "unrepresentable":
                    for pointer, value in fields.items():
                        if not isinstance(pointer, str) or not pointer.startswith("/"):
                            raise Invalid("unrepresentable sidecar key must be a JSON pointer", path=pointer)
                        hub["_unrepresentable"][pointer] = deep_copy(value)
                    continue
                bucket = hub["_unknown"].setdefault(str(origin_version), {})
                for pointer, value in fields.items():
                    if not isinstance(pointer, str) or not pointer.startswith("/"):
                        raise Invalid("unknown field key must be a JSON pointer", path=pointer)
                    bucket[pointer] = deep_copy(value)
        consumed.add(definition.unknown_field_path)

        # An authoritative fallback always wins over the lossy rendered value:
        # a v1 boolean cannot distinguish Private from Cluster, so the parked
        # enum is restored whenever this version reads the object back.
        for pointer, fallback in hub["_unrepresentable"].items():
            set_pointer(hub, pointer, deep_copy(fallback))

        for pointer, value in flatten_fields(source).items():
            if pointer.startswith("/metadata/") and pointer.split("/")[-1] in {
                "name",
                "namespace",
                "uid",
                "generation",
                "resourceVersion",
                "creationTimestamp",
                "managedFields",
            }:
                continue
            # An empty container is structural scaffolding, not an unknown
            # user field: skipping it keeps round trips free of noise.
            if isinstance(value, Mapping) and not value:
                continue
            if any(self._contains_pointer(root, pointer) for root in consumed):
                continue
            bucket = hub["_unknown"].setdefault(definition.name, {})
            bucket[pointer] = deep_copy(value)
        hub["_explicit"] = sorted(explicit)
        return hub, warnings

    def encode(self, hub: Mapping[str, Any], definition: VersionDefinition) -> tuple[dict[str, Any], list[str]]:
        output: dict[str, Any] = {"metadata": {}, "spec": {}, "status": {}}
        warnings: list[str] = []
        unrepresentable = self._unrepresentable_view(hub)
        for rule in definition.fields:
            value = get_pointer(hub, rule.canonical, MISSING)
            if value is MISSING:
                if rule.required:
                    raise Invalid(
                        "canonical object cannot satisfy target required field",
                        version=definition.name,
                        field=rule.external,
                    )
                if rule.has_default:
                    value = deep_copy(rule.default)
                    warnings.append(f"defaulted {rule.external}")
                else:
                    continue
            value = self._normalize_from_canonical(rule.canonical, value, definition.name)
            set_pointer(output, rule.external, value)
            if rule.canonical in unrepresentable:
                warnings.append(
                    f"{definition.name} cannot render {rule.canonical}; authoritative value kept in sidecar"
                )

        unknown: dict[str, dict[str, Any]] = {}
        raw_unknown = hub.get("_unknown", {})
        if raw_unknown:
            if not isinstance(raw_unknown, Mapping):
                raise Invalid("canonical unknown sidecar must be an object")
            for origin_version, fields in raw_unknown.items():
                if not isinstance(fields, Mapping):
                    raise Invalid("canonical unknown version bucket must be an object")
                for pointer, value in fields.items():
                    if origin_version == definition.name and not self._conflicts_with_rendered(pointer, definition):
                        set_pointer(output, str(pointer), value)
                    else:
                        unknown.setdefault(str(origin_version), {})[str(pointer)] = deep_copy(value)

        known_canonical = {rule.canonical for rule in definition.fields}
        for root in ("metadata", "spec", "status"):
            part = hub.get(root, {})
            for pointer, value in flatten_fields(part, (root,)).items():
                if any(self._contains_pointer(known, pointer) for known in known_canonical):
                    continue
                unknown.setdefault("canonical", {})[pointer] = deep_copy(value)

        parked = {
            pointer: deep_copy(get_pointer(hub, pointer))
            for pointer in self._unrepresentable_view(hub)
            if not self._is_renderable(pointer, get_pointer(hub, pointer), definition.name)
        }
        # Also park authoritative values this version cannot render even when
        # no fallback existed yet (first projection into a lossy version).
        for rule in definition.fields:
            value = get_pointer(hub, rule.canonical, MISSING)
            if value is MISSING or rule.canonical in parked:
                continue
            if not self._is_renderable(rule.canonical, value, definition.name):
                parked[rule.canonical] = deep_copy(value)
        if parked:
            unknown["unrepresentable"] = parked
        if unknown:
            set_pointer(output, definition.unknown_field_path, unknown)
        self._prune_empty(output)
        return output, warnings

    @staticmethod
    def _unrepresentable_view(hub: Mapping[str, Any]) -> dict[str, Any]:
        raw = hub.get("_unrepresentable", {})
        if not raw:
            return {}
        if not isinstance(raw, Mapping):
            raise Invalid("canonical unrepresentable sidecar must be an object")
        view: dict[str, Any] = {}
        for pointer, value in raw.items():
            if not isinstance(pointer, str) or not pointer.startswith("/"):
                raise Invalid("unrepresentable sidecar key must be a JSON pointer", path=str(pointer))
            view[pointer] = value
        return view

    @staticmethod
    def _is_renderable(canonical_path: str, value: Any, version: str) -> bool:
        allowed = LOSSY_ENUM_PATHS.get(canonical_path, {}).get(version)
        if allowed is None:
            return True
        return value in allowed

    def translate_paths(
        self,
        paths: Iterable[str],
        source_version: str,
        target_version: str,
        snapshot: RegistrySnapshot,
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        source = snapshot.version(source_version)
        target = snapshot.version(target_version)
        external_to_canonical = source.external_to_canonical
        canonical_to_external = target.canonical_to_external
        rendered: set[str] = set()
        warnings: list[str] = []
        for path in paths:
            canonical = self._best_mapping(path, external_to_canonical)
            if canonical is None:
                canonical = f"/unknown/{source_version}{path}"
                warnings.append(f"unmapped source field {path}")
            external = self._best_mapping(canonical, canonical_to_external)
            if external is None:
                rendered.add(canonical)
                warnings.append(f"target {target_version} cannot render {canonical}")
            else:
                rendered.add(external)
        return frozenset(rendered), tuple(warnings)

    def external_to_canonical_paths(
        self, paths: Iterable[str], version: str, snapshot: RegistrySnapshot
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        definition = snapshot.version(version)
        mapping = definition.external_to_canonical
        result: set[str] = set()
        warnings: list[str] = []
        for path in paths:
            translated = self._best_mapping(path, mapping)
            if translated is None:
                translated = f"/unknown/{version}{path}"
                warnings.append(f"unmapped source field {path}")
            result.add(translated)
        return frozenset(result), tuple(warnings)

    def canonical_to_external_paths(
        self, paths: Iterable[str], version: str, snapshot: RegistrySnapshot
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        definition = snapshot.version(version)
        mapping = definition.canonical_to_external
        result: set[str] = set()
        warnings: list[str] = []
        for path in paths:
            if path.startswith("/unknown/"):
                warnings.append(f"target {version} cannot render {path}")
                result.add(path)
                continue
            translated = self._best_mapping(path, mapping)
            if translated is None:
                warnings.append(f"target {version} cannot render {path}")
                result.add(path)
            else:
                result.add(translated)
        return frozenset(result), tuple(warnings)

    @staticmethod
    def _best_mapping(path: str, mapping: Mapping[str, str]) -> str | None:
        candidates = [root for root in mapping if path == root or path.startswith(root + "/")]
        if not candidates:
            return None
        root = max(candidates, key=len)
        return mapping[root] + path[len(root) :]

    @staticmethod
    def _contains_pointer(root: str, candidate: str) -> bool:
        return candidate == root or candidate.startswith(root + "/")

    @staticmethod
    def _conflicts_with_rendered(pointer: str, definition: VersionDefinition) -> bool:
        return any(
            pointer == rule.external
            or pointer.startswith(rule.external + "/")
            or rule.external.startswith(pointer + "/")
            for rule in definition.fields
        )

    @staticmethod
    def _prune_empty(value: MutableMapping[str, Any]) -> None:
        for key in list(value):
            child = value[key]
            if isinstance(child, MutableMapping):
                ConversionEngine._prune_empty(child)
                if not child:
                    del value[key]

    @staticmethod
    def _normalize_to_canonical(path: str, value: Any, version: str) -> Any:
        if path == "/spec/exposure":
            if version == "v1":
                if not isinstance(value, bool):
                    raise Invalid("v1 spec.public must be boolean")
                return "Public" if value else "Private"
            if value not in {"Public", "Private", "Cluster"}:
                raise Invalid("invalid v2 exposure", value=value)
        if path in {"/spec/replicas", "/status/readyReplicas"}:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise Invalid("replica field must be a non-negative integer", field=path)
        if path == "/spec/image" and (not isinstance(value, str) or not value.strip()):
            raise Invalid("image must be a non-empty string")
        return deep_copy(value)

    @staticmethod
    def _normalize_from_canonical(path: str, value: Any, version: str) -> Any:
        if path == "/spec/exposure" and version == "v1":
            return value == "Public"
        return deep_copy(value)
