"""Lossless round-trip semantics when a lossy client version updates a resource.

Scenarios under pin:

* Unknown fields are kept in version-tagged sidecars and survive a replace
  performed by a client that has never heard of them.
* Renamed known fields keep one logical value across versions.
* Values a lossy version cannot render (the v2 ``Cluster`` exposure) are kept
  verbatim instead of being folded into the nearest representable default.
* Server-applied defaults are never recorded as fields the client wrote.
* A full v2 -> v1 update -> storage migration -> restart -> v2 read leaves
  every untouched field byte-identical.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from typebridge.conversion import ConversionEngine
from typebridge.registry import Registry, default_registry_mapping
from typebridge.migrate import MigrationRunner
from typebridge.model import digest_json
from typebridge.service import TypeBridgeService


V2_BODY = {
    "metadata": {"name": "web", "labels": {"tier": "frontend"}},
    "spec": {
        "replicas": 4,
        "container": {"image": "example/web:1"},
        "network": {"exposure": "Cluster"},
        "strategy": {"type": "BlueGreen"},
        "vendor": {"flag": True, "tier": "gold"},
    },
    "status": {"availableReplicas": 3},
}


class EngineRoundTripTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = Registry.from_mapping(default_registry_mapping())
        self.snapshot = self.registry.current()
        self.engine = ConversionEngine()

    def test_v2_v1_v2_keeps_every_field_including_cluster(self) -> None:
        v1 = self.engine.convert(V2_BODY, "v2", "v1", self.snapshot)
        restored = self.engine.convert(v1.object, "v1", "v2", self.snapshot)
        self.assertEqual(restored.object["spec"], V2_BODY["spec"])
        self.assertEqual(restored.object["status"], V2_BODY["status"])
        self.assertEqual(restored.object["metadata"]["labels"], V2_BODY["metadata"]["labels"])

    def test_cluster_exposure_does_not_become_private(self) -> None:
        v1 = self.engine.convert(V2_BODY, "v2", "v1", self.snapshot)
        # v1 can only render a boolean; the authoritative enum rides in the sidecar.
        self.assertFalse(v1.object["spec"]["public"])
        restored = self.engine.convert(v1.object, "v1", "v2", self.snapshot)
        self.assertEqual(restored.object["spec"]["network"]["exposure"], "Cluster")

    def test_defaults_are_distinct_from_explicit_values(self) -> None:
        # The v1 client omits size/public/ready entirely; only image is user data.
        body = {"metadata": {"name": "x"}, "spec": {"image": "img:1"}}
        hub, warnings = self.engine.canonicalize(body, "v1", self.snapshot)
        explicit = self.engine.explicit_canonical_paths(body, "v1", self.snapshot)
        self.assertEqual(explicit, {"/spec/image", "/metadata/name"})
        self.assertNotIn("/spec/replicas", explicit)
        self.assertNotIn("/spec/exposure", explicit)
        self.assertNotIn("/status/readyReplicas", explicit)
        # Defaults still render for a lossy read, but are marked as defaulted.
        self.assertTrue(any("defaulted" in item for item in warnings))
        self.assertEqual(hub["spec"]["replicas"], 1)

    def test_explicit_false_is_treated_as_a_user_write(self) -> None:
        body = {"metadata": {"name": "x"}, "spec": {"image": "img:1", "public": False}}
        explicit = self.engine.explicit_canonical_paths(body, "v1", self.snapshot)
        self.assertIn("/spec/exposure", explicit)

    def test_renamed_fields_map_to_one_logical_value(self) -> None:
        v1 = {
            "metadata": {"name": "x"},
            "spec": {"size": 5, "image": "img:1", "public": True},
            "status": {"ready": 2},
        }
        v2 = self.engine.convert(v1, "v1", "v2", self.snapshot).object
        self.assertEqual(v2["spec"]["replicas"], 5)
        self.assertEqual(v2["spec"]["container"]["image"], "img:1")
        self.assertEqual(v2["spec"]["network"]["exposure"], "Public")
        self.assertEqual(v2["status"]["availableReplicas"], 2)
        again = self.engine.convert(v2, "v2", "v1", self.snapshot).object
        self.assertEqual(again["spec"]["size"], 5)
        self.assertTrue(again["spec"]["public"])
        self.assertEqual(again["status"]["ready"], 2)

    def test_unknown_fields_remain_version_tagged(self) -> None:
        v1 = {
            "metadata": {"name": "x"},
            "spec": {"size": 1, "image": "img:1", "legacyNote": "keep-me"},
        }
        v2 = self.engine.convert(v1, "v1", "v2", self.snapshot).object
        sidecar = v2["x-typebridge-unknown"]
        self.assertEqual(sidecar["v1"]["/spec/legacyNote"], "keep-me")
        back = self.engine.convert(v2, "v2", "v1", self.snapshot).object
        self.assertEqual(back["spec"]["legacyNote"], "keep-me")


class ServiceReplaceMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "db.sqlite"
        self.service = TypeBridgeService.open(self.path)
        self.service.create("v2", "default", V2_BODY, field_manager="new-client")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _v1_client_replace(self, *, mutate) -> dict:
        view = self.service.get("v1", "default", "web")
        rv = int(view["metadata"]["resourceVersion"])
        # A real old client only understands v1 fields and never echoes the
        # version-tagged unknown sidecar.
        view.pop("x-typebridge-unknown", None)
        view["metadata"].pop("managedFields", None)
        mutate(view)
        self.service.replace(
            "v1",
            "default",
            "web",
            view,
            expected_resource_version=rv,
            field_manager="old-client",
        )
        return self.service.get("v2", "default", "web")

    def test_replace_keeps_v2_only_strategy_and_vendor_extension(self) -> None:
        after = self._v1_client_replace(mutate=lambda view: view["spec"].__setitem__("size", 9))
        self.assertEqual(after["spec"]["strategy"]["type"], "BlueGreen")
        self.assertEqual(after["spec"]["vendor"], {"flag": True, "tier": "gold"})
        self.assertEqual(after["spec"]["network"]["exposure"], "Cluster")

    def test_replace_applies_explicitly_modified_known_field(self) -> None:
        after = self._v1_client_replace(mutate=lambda view: view["spec"].__setitem__("size", 9))
        self.assertEqual(after["spec"]["replicas"], 9)
        self.assertEqual(after["metadata"]["generation"], 2)

    def test_replace_explicit_public_overrides_cluster_fallback(self) -> None:
        def mutate(view: dict) -> None:
            view["spec"]["public"] = True
        after = self._v1_client_replace(mutate=mutate)
        self.assertEqual(after["spec"]["network"]["exposure"], "Public")

    def test_replace_explicit_empty_label_map_is_a_real_removal(self) -> None:
        # A shared known field is only removed when the client explicitly
        # sends the empty map; mere omission must not touch it.
        def mutate(view: dict) -> None:
            view["metadata"]["labels"] = {}
        after = self._v1_client_replace(mutate=mutate)
        self.assertEqual(after["metadata"].get("labels", {}), {})

    def test_omitted_shared_field_is_left_untouched(self) -> None:
        # The v1 view always renders labels, but a hand-written body that
        # omits them must not erase labels written by another manager.
        rv = int(self.service.get("v1", "default", "web")["metadata"]["resourceVersion"])
        body = {
            "metadata": {"name": "web"},
            "spec": {"size": 1, "image": "example/web:1"},
        }
        self.service.replace(
            "v1", "default", "web", body, expected_resource_version=rv, field_manager="old-client"
        )
        after = self.service.get("v2", "default", "web")
        self.assertEqual(after["metadata"]["labels"], {"tier": "frontend"})

    def test_untouched_fields_are_byte_identical_after_round_trip(self) -> None:
        before = self.service.get("v2", "default", "web")
        before_untouched = {
            "strategy": before["spec"]["strategy"],
            "vendor": before["spec"]["vendor"],
            "network": before["spec"]["network"],
            "image": before["spec"]["container"]["image"],
            "labels": before["metadata"]["labels"],
            "status": before["status"],
        }
        after = self._v1_client_replace(mutate=lambda view: view["spec"].__setitem__("size", 6))
        after_untouched = {
            "strategy": after["spec"]["strategy"],
            "vendor": after["spec"]["vendor"],
            "network": after["spec"]["network"],
            "image": after["spec"]["container"]["image"],
            "labels": after["metadata"]["labels"],
            "status": after["status"],
        }
        self.assertEqual(digest_json(after_untouched), digest_json(before_untouched))

    def test_ownership_only_covers_fields_the_old_client_actually_wrote(self) -> None:
        self._v1_client_replace(mutate=lambda view: view["spec"].__setitem__("size", 9))
        rendered = self.service.get("v1", "default", "web")
        managers = {entry["manager"]: entry for entry in rendered["metadata"]["managedFields"]}
        old_fields = set(managers["old-client"]["fields"])
        # Defaulted size/public/ready must not be claimed just because the
        # server filled defaults while decoding the v1 body.
        self.assertIn("/spec/size", old_fields)
        self.assertNotIn("/spec/public", old_fields)
        self.assertNotIn("/status/ready", old_fields)


class SsaPreservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "db.sqlite"
        self.service = TypeBridgeService.open(self.path)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_v2_apply_keeps_v1_extension_it_does_not_own(self) -> None:
        self.service.create(
            "v1",
            "default",
            {
                "metadata": {"name": "d"},
                "spec": {"size": 2, "image": "img:1", "legacyColor": "blue"},
            },
            field_manager="old-client",
        )
        self.service.apply(
            "v2",
            "default",
            "d",
            {"metadata": {"name": "d"}, "spec": {"replicas": 5, "container": {"image": "img:2"}}},
            field_manager="new-client",
            force=True,
        )
        v1 = self.service.get("v1", "default", "d")
        self.assertEqual(v1["spec"]["legacyColor"], "blue")
        self.assertEqual(v1["spec"]["size"], 5)

    def test_lossy_apply_echoing_projection_keeps_parked_cluster(self) -> None:
        self.service.create(
            "v2",
            "default",
            {
                "metadata": {"name": "d"},
                "spec": {
                    "replicas": 5,
                    "container": {"image": "img:1"},
                    "network": {"exposure": "Cluster"},
                },
            },
            field_manager="new-client",
        )
        self.service.apply(
            "v1",
            "default",
            "d",
            {"metadata": {"name": "d"}, "spec": {"size": 7, "image": "img:1", "public": False}},
            field_manager="old-client",
            force=True,
        )
        back = self.service.get("v2", "default", "d")
        self.assertEqual(back["spec"]["network"]["exposure"], "Cluster")
        self.assertEqual(back["spec"]["replicas"], 7)

    def test_repeated_v1_v2_cycles_are_stable(self) -> None:
        self.service.create("v2", "default", V2_BODY, field_manager="new-client")
        original = self.service.get("v2", "default", "web")
        for cycle in range(3):
            view = self.service.get("v1", "default", "web")
            rv = int(view["metadata"]["resourceVersion"])
            view.pop("x-typebridge-unknown", None)
            view["metadata"].pop("managedFields", None)
            view["spec"]["size"] = 10 + cycle
            self.service.replace(
                "v1",
                "default",
                "web",
                view,
                expected_resource_version=rv,
                field_manager="old-client",
            )
        final = self.service.get("v2", "default", "web")
        self.assertEqual(final["spec"]["replicas"], 12)
        self.assertEqual(final["spec"]["strategy"]["type"], "BlueGreen")
        self.assertEqual(final["spec"]["vendor"], {"flag": True, "tier": "gold"})
        self.assertEqual(final["spec"]["network"]["exposure"], "Cluster")
        self.assertEqual(final["spec"]["container"]["image"], original["spec"]["container"]["image"])


class MigrationRestartRoundTripTests(unittest.TestCase):
    def test_full_v2_read_matches_after_v1_update_migration_and_restart(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "db.sqlite"
        service = TypeBridgeService.open(path)
        service.create("v2", "default", V2_BODY, field_manager="new-client")
        before = service.get("v2", "default", "web")
        before_untouched = digest_json(
            {
                "strategy": before["spec"]["strategy"],
                "vendor": before["spec"]["vendor"],
                "network": before["spec"]["network"],
                "image": before["spec"]["container"]["image"],
                "labels": before["metadata"]["labels"],
                "status": before["status"],
            }
        )

        # Old v1 client changes one field while storage is still v1.
        view = service.get("v1", "default", "web")
        rv = int(view["metadata"]["resourceVersion"])
        view.pop("x-typebridge-unknown", None)
        view["metadata"].pop("managedFields", None)
        view["spec"]["size"] = 7
        service.replace(
            "v1", "default", "web", view, expected_resource_version=rv, field_manager="old-client"
        )

        # Roll the storage version, migrate every object, then restart the
        # process against the same database file.
        service.publish_registry(default_registry_mapping(storage_version="v2", revision=2), source="test")
        runner = MigrationRunner(service, worker_id="test-worker")
        runner.create(run_id="run-1")
        batches = runner.run_to_completion("run-1", batch_size=2)
        self.assertEqual(batches[-1].state, "Completed")

        restarted = TypeBridgeService.open(path, storage_version="v1")
        final = restarted.get("v2", "default", "web")
        self.assertEqual(final["spec"]["replicas"], 7)
        final_untouched = digest_json(
            {
                "strategy": final["spec"]["strategy"],
                "vendor": final["spec"]["vendor"],
                "network": final["spec"]["network"],
                "image": final["spec"]["container"]["image"],
                "labels": final["metadata"]["labels"],
                "status": final["status"],
            }
        )
        self.assertEqual(final_untouched, before_untouched)
        with restarted.database.read() as tx:
            record = tx.require_resource(__import__("typebridge.model", fromlist=["ResourceKey"]).ResourceKey("default", "web"))
        self.assertEqual(record.storage_version, "v2")


if __name__ == "__main__":
    unittest.main()
