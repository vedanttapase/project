import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support import PASSWORD, StoreFixture  # noqa: E402
from product_store import (  # noqa: E402
    Conflict, Forbidden, NotFound, ProductError, Store, Unauthorized, ValidationFailed,
)
from auth_core import Permission  # noqa: E402

SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]
RTSP = "rtsp://viewer-user:Cam-Secret-Pw-99@192.168.10.20:554/stream1?token=TOK-ABC"


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self.fx = StoreFixture()
        self.s = self.fx.store

    def tearDown(self):
        self.fx.close()


class TestUsersAndSessions(StoreTestCase):
    def test_create_user_and_password_never_stored_plaintext(self):
        user = self.s.create_user("alice", PASSWORD, "operator")
        self.assertEqual(user["role"], "operator")
        self.assertNotIn("password", user)
        raw = self.fx.db_path.read_bytes()
        self.assertNotIn(PASSWORD.encode(), raw)

    def test_duplicate_username_conflicts(self):
        self.s.create_user("alice", PASSWORD, "viewer")
        with self.assertRaises(Conflict):
            self.s.create_user("alice", PASSWORD, "admin")

    def test_invalid_username_role_and_password_rejected(self):
        for args in [("a", PASSWORD, "viewer"), ("bad name!", PASSWORD, "viewer"),
                     ("okuser", PASSWORD, "superuser"), ("okuser", "short", "viewer")]:
            with self.subTest(args=args):
                with self.assertRaises(ValidationFailed):
                    self.s.create_user(*args)

    def test_authenticate_success_and_failures(self):
        self.s.create_user("alice", PASSWORD, "viewer")
        self.assertEqual(self.s.authenticate("alice", PASSWORD)["username"], "alice")
        self.assertIsNone(self.s.authenticate("alice", "wrong-password-xx"))
        self.assertIsNone(self.s.authenticate("nobody", PASSWORD))

    def test_inactive_user_cannot_authenticate_or_use_session(self):
        user = self.s.create_user("alice", PASSWORD, "admin")
        session = self.s.create_session(user["id"])
        with sqlite3.connect(self.fx.db_path) as c:
            c.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user["id"],))
        self.assertIsNone(self.s.authenticate("alice", PASSWORD))
        self.assertIsNone(self.s.user_for_token(session["token"]))

    def test_session_resolves_until_expiry_then_fails(self):
        user = self.s.create_user("alice", PASSWORD, "viewer")
        session = self.s.create_session(user["id"], now=1000.0, ttl_seconds=60)
        self.assertEqual(self.s.user_for_token(session["token"], now=1059.0)["id"], user["id"])
        self.assertIsNone(self.s.user_for_token(session["token"], now=1060.0))

    def test_session_token_not_stored_plaintext_and_revocable(self):
        user = self.s.create_user("alice", PASSWORD, "viewer")
        session = self.s.create_session(user["id"])
        self.assertNotIn(session["token"].encode(), self.fx.db_path.read_bytes())
        self.s.revoke_session(session["token"])
        self.assertIsNone(self.s.user_for_token(session["token"]))

    def test_bad_tokens_rejected(self):
        for bad in [None, "", "x" * 300, "not-a-token"]:
            with self.subTest(token=bad):
                self.assertIsNone(self.s.user_for_token(bad))

    def test_purge_expired_sessions(self):
        user = self.s.create_user("alice", PASSWORD, "viewer")
        self.s.create_session(user["id"], now=1000.0, ttl_seconds=10)
        live = self.s.create_session(user["id"], now=1000.0, ttl_seconds=10_000)
        self.assertEqual(self.s.purge_expired_sessions(now=2000.0), 1)
        self.assertIsNotNone(self.s.user_for_token(live["token"], now=2000.0))

    def test_require_enforces_roles(self):
        viewer = self.fx.make_user("vee", "viewer")
        operator = self.fx.make_user("ops", "operator")
        self.assertEqual(Store.require(viewer, Permission.VIEW)["username"], "vee")
        with self.assertRaises(Forbidden):
            Store.require(viewer, Permission.MANAGE_INCIDENTS)
        with self.assertRaises(Forbidden):
            Store.require(operator, Permission.MANAGE_RULES)
        with self.assertRaises(Unauthorized):
            Store.require(None, Permission.VIEW)


class TestCameras(StoreTestCase):
    def test_device_and_rtsp_cameras(self):
        dev = self.s.add_camera("Front webcam", "0", "Lobby")
        rtsp = self.s.add_camera("Gate", RTSP, "North")
        self.assertEqual(dev["camera_type"], "device")
        self.assertEqual(dev["source_display"], "device:0")
        self.assertEqual(rtsp["camera_type"], "rtsp")
        self.assertEqual(rtsp["source_display"], "rtsp://192.168.10.20:554/stream1")
        self.assertEqual(len(self.s.list_cameras()), 2)

    def test_credentials_never_in_public_data_or_database_bytes(self):
        cam = self.s.add_camera("Gate", RTSP)
        public = repr(cam) + repr(self.s.list_cameras())
        for secret in ["Cam-Secret-Pw-99", "TOK-ABC", "viewer-user"]:
            self.assertNotIn(secret, public)
            self.assertNotIn(secret.encode(), self.fx.db_path.read_bytes())

    def test_camera_source_decrypts_only_for_worker(self):
        cam = self.s.add_camera("Gate", RTSP)
        self.assertEqual(self.s.camera_source(cam["id"]), RTSP)

    def test_invalid_source_rejected_without_echo(self):
        with self.assertRaises(ValidationFailed) as ctx:
            self.s.add_camera("Bad", "http://user:Hidden-Pw-123@host/x")
        self.assertNotIn("Hidden-Pw-123", str(ctx.exception))

    def test_registration_needs_key(self):
        keyless = StoreFixture(with_key=False)
        try:
            with self.assertRaises(ProductError):
                keyless.store.add_camera("Gate", RTSP)
        finally:
            keyless.close()

    def test_update_and_delete(self):
        cam = self.s.add_camera("Gate", "0")
        updated = self.s.update_camera(cam["id"], name="Gate 2", zone="South")
        self.assertEqual((updated["name"], updated["zone"]), ("Gate 2", "South"))
        self.s.delete_camera(cam["id"])
        with self.assertRaises(NotFound):
            self.s.get_camera(cam["id"])
        with self.assertRaises(NotFound):
            self.s.delete_camera(cam["id"])


class TestRules(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.cam = self.s.add_camera("Gate", "0")

    def test_create_and_list_valid_rules(self):
        rule = self.s.create_rule("Gate zone", "restricted_zone", {"polygon": SQUARE}, "High", camera_id=self.cam["id"])
        self.assertEqual(rule["config"]["polygon"], SQUARE)
        self.s.create_rule("Bench", "loitering", {"polygon": SQUARE, "threshold_seconds": 30}, "Medium")
        self.assertEqual(len(self.s.list_rules()), 2)

    def test_invalid_rule_parameters_rejected(self):
        cases = [
            ("R", "bogus", {"polygon": SQUARE}, "High"),
            ("R", "restricted_zone", {"polygon": [[0, 0], [1, 1]]}, "High"),
            ("R", "loitering", {"polygon": SQUARE, "threshold_seconds": 0}, "Medium"),
            ("R", "crowd_density", {"polygon": SQUARE, "max_people": -2}, "High"),
            ("R", "crowd_density", {"polygon": SQUARE, "max_people": 3}, "Critical"),
            ("", "crowd_density", {"polygon": SQUARE, "max_people": 3}, "High"),
        ]
        for name, rtype, config, sev in cases:
            with self.subTest(rule=rtype, config=config):
                with self.assertRaises(ValidationFailed):
                    self.s.create_rule(name, rtype, config, sev)

    def test_rule_for_unknown_camera_is_not_found(self):
        with self.assertRaises(NotFound):
            self.s.create_rule("R", "crowd_density", {"polygon": SQUARE, "max_people": 3}, "High", camera_id="missing")

    def test_disabled_rules_are_not_loaded_for_cameras(self):
        rule = self.s.create_rule("Gate zone", "restricted_zone", {"polygon": SQUARE}, "High", camera_id=self.cam["id"])
        self.assertEqual(len(self.s.enabled_rules_for_camera(self.cam["id"])), 1)
        self.s.set_rule_enabled(rule["id"], False)
        self.assertEqual(self.s.enabled_rules_for_camera(self.cam["id"]), [])
        self.s.delete_rule(rule["id"])
        with self.assertRaises(NotFound):
            self.s.get_rule(rule["id"])

    def test_global_rule_applies_to_every_camera(self):
        self.s.create_rule("Global", "crowd_density", {"polygon": SQUARE, "max_people": 3}, "High")
        other = self.s.add_camera("Other", "1")
        self.assertEqual(len(self.s.enabled_rules_for_camera(other["id"])), 1)


class TestDetections(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.cam = self.s.add_camera("Gate", "0")

    def test_record_and_filter_history(self):
        det = [{"class_name": "person", "track_id": 4, "confidence": 0.91, "bbox": [1, 2, 30, 40]},
               {"class_name": "car", "track_id": None, "confidence": 0.5, "bbox": [0, 0, 5, 5]}]
        self.assertEqual(self.s.record_detections(self.cam["id"], "2026-11-06T10:00:00+00:00", det), 2)
        people = self.s.detection_history(camera_id=self.cam["id"], class_name="person")
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["track_id"], 4)
        self.assertEqual(people[0]["bbox"], [1.0, 2.0, 30.0, 40.0])
        window = self.s.detection_history(since="2026-11-06T11:00:00+00:00")
        self.assertEqual(window, [])

    def test_invalid_detection_values_rejected(self):
        bad_items = [
            {"confidence": 1.5, "bbox": [0, 0, 1, 1]},
            {"confidence": 0.5, "bbox": [0, 0, 1]},
            {"confidence": 0.5, "bbox": [0, 0, float("nan"), 1]},
        ]
        for item in bad_items:
            with self.subTest(item=item):
                with self.assertRaises(ValidationFailed):
                    self.s.record_detections(self.cam["id"], "2026-11-06T10:00:00+00:00", [item])

    def test_batch_size_and_limit_bounded(self):
        with self.assertRaises(ValidationFailed):
            self.s.record_detections(self.cam["id"], "t", [{"confidence": 0.5, "bbox": [0, 0, 1, 1]}] * 501)
        with self.assertRaises(ValidationFailed):
            self.s.detection_history(limit=0)
        with self.assertRaises(ValidationFailed):
            self.s.detection_history(limit=5000)


class TestIncidents(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.viewer = self.fx.make_user("vee", "viewer")
        self.operator = self.fx.make_user("ops", "operator")
        self.cam = self.s.add_camera("Gate", "0")

    def _incident(self, event_type="restricted_zone_entry", jpeg=b"\xff\xd8\xff\xe0" + b"x" * 40):
        event = {"event_type": event_type, "camera_id": self.cam["id"], "timestamp": 1.0,
                 "severity": "High", "details": {"track_id": 9}}
        return self.s.record_triggered_event(rule_id=None, event=event, jpeg=jpeg, observed_at="2026-11-06T10:00:00+00:00")

    def test_triggered_event_creates_linked_incident_and_evidence(self):
        inc = self._incident()
        self.assertEqual(inc["status"], "Needs review")
        self.assertEqual(inc["events"][0]["details"]["track_id"], 9)
        self.assertEqual(len(inc["evidence"]), 1)
        data, mime = self.s.evidence_bytes(inc["evidence"][0]["id"])
        self.assertEqual(mime, "image/jpeg")
        self.assertTrue(data.startswith(b"\xff\xd8\xff"))

    def test_failed_insert_leaves_no_orphan_evidence(self):
        bad_event = {"event_type": "loitering", "camera_id": self.cam["id"], "timestamp": 1.0,
                     "severity": "Medium", "details": {"not_json": object()}}
        before = len(self.s.list_incidents())
        with self.assertRaises(TypeError):
            self.s.record_triggered_event(rule_id=None, event=bad_event,
                                          jpeg=b"\xff\xd8\xff\xe0" + b"x" * 40, observed_at="t")
        self.assertEqual(len(self.s.list_incidents()), before)
        self.assertEqual(list(self.fx.evidence_dir.glob("*")), [])

    def test_unknown_event_type_rejected(self):
        with self.assertRaises(ValidationFailed):
            self.s.record_triggered_event(rule_id=None, event={"event_type": "x", "camera_id": "c",
                                                               "severity": "High", "details": {}},
                                          jpeg=b"\xff\xd8\xff" + b"x" * 10, observed_at="t")

    def test_status_workflow_and_history(self):
        inc = self._incident()
        self.s.update_incident_status(inc["id"], self.operator, "Acknowledged", note="Checked camera")
        self.s.update_incident_status(inc["id"], self.operator, "Resolved")
        self.s.update_incident_status(inc["id"], self.operator, "Needs review")
        final = self.s.get_incident(inc["id"])
        self.assertEqual(final["status"], "Needs review")
        self.assertEqual(final["note"], "Checked camera")  # a status change without note keeps it
        actions = [a["action"] for a in self.s.incident_history(inc["id"])]
        self.assertEqual(actions, ["reviewed", "resolved", "reopened"])
        self.assertEqual(self.s.incident_history(inc["id"])[0]["username"], "ops")

    def test_false_positive_and_open_count(self):
        inc = self._incident()
        self.assertEqual(self.s.analytics()["open_incidents"], 1)
        self.s.update_incident_status(inc["id"], self.operator, "Dismissed")
        self.assertEqual(self.s.analytics()["open_incidents"], 0)
        self.assertEqual(self.s.incident_history(inc["id"])[0]["action"], "false_positive")

    def test_viewer_cannot_change_incidents(self):
        inc = self._incident()
        with self.assertRaises(Forbidden):
            self.s.update_incident_status(inc["id"], self.viewer, "Resolved")
        with self.assertRaises(Forbidden):
            self.s.add_incident_note(inc["id"], self.viewer, "note")
        self.assertEqual(self.s.get_incident(inc["id"])["status"], "Needs review")

    def test_notes_recorded_in_history(self):
        inc = self._incident()
        self.s.add_incident_note(inc["id"], self.operator, "  Person left the zone  ")
        history = self.s.incident_history(inc["id"])
        self.assertEqual(history[-1]["action"], "note")
        self.assertEqual(history[-1]["note"], "Person left the zone")

    def test_filters_and_search(self):
        self._incident("restricted_zone_entry")
        self._incident("loitering")
        self.assertEqual(len(self.s.list_incidents(incident_type="loitering")), 1)
        self.assertEqual(len(self.s.list_incidents(status="Needs review")), 2)
        self.assertEqual(len(self.s.list_incidents(search="restricted")), 1)
        self.assertEqual(self.s.list_incidents(search="%"), [])  # wildcard is escaped, not matched
        with self.assertRaises(ValidationFailed):
            self.s.list_incidents(status="Monitoring")

    def test_unknown_incident_is_not_found(self):
        with self.assertRaises(NotFound):
            self.s.get_incident(999)
        with self.assertRaises(NotFound):
            self.s.update_incident_status(999, self.operator, "Resolved")

    def test_evidence_for_missing_file_is_not_found(self):
        inc = self._incident()
        for f in self.fx.evidence_dir.glob("*.jpg"):
            f.unlink()
        with self.assertRaises(NotFound):
            self.s.evidence_bytes(inc["evidence"][0]["id"])


class TestAnalytics(StoreTestCase):
    def test_counts_reflect_stored_rows_only(self):
        self.assertEqual(self.s.analytics()["open_incidents"], 0)
        cam = self.s.add_camera("Gate", "0")
        self.s.record_detections(cam["id"], "2026-11-06T10:00:00+00:00",
                                 [{"confidence": 0.9, "bbox": [0, 0, 1, 1]}, {"confidence": 0.8, "bbox": [0, 0, 2, 2]}])
        data = self.s.analytics()
        self.assertEqual(data["detections_by_camera"], [{"camera_id": cam["id"], "detections": 2,
                                                          "last_seen": "2026-11-06T10:00:00+00:00"}])


if __name__ == "__main__":
    unittest.main()
