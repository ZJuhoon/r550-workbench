#!/usr/bin/env python3

from __future__ import annotations

import importlib
import os
import tempfile
import time
import unittest
from pathlib import Path


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        os.environ["ROBOCUP_DATA_DIR"] = cls.directory.name
        os.environ["ROBOCUP_SESSION_SECRET"] = "s" * 64
        os.environ["ROBOCUP_BRIDGE_TOKEN"] = "b" * 64
        os.environ["ROBOCUP_ADMIN_USER"] = "admin"
        cls.app_module = importlib.import_module("app")
        os.environ["ROBOCUP_ADMIN_PASSWORD_HASH"] = cls.app_module.make_password_hash("test-password")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()

    def test_password_roundtrip(self) -> None:
        encoded = self.app_module.make_password_hash("secret")
        self.assertTrue(self.app_module.verify_password("secret", encoded))
        self.assertFalse(self.app_module.verify_password("wrong", encoded))

    def test_session_signature_and_expiry(self) -> None:
        session = self.app_module.create_session("admin", now=time.time())
        self.assertEqual(self.app_module.verify_session(session), "admin")
        broken = session[:-1] + ("0" if session[-1] != "0" else "1")
        self.assertIsNone(self.app_module.verify_session(broken))

    def test_command_validation_and_queue(self) -> None:
        module = self.app_module
        command = module.STORE.enqueue("search", "去客厅寻找香蕉", True, "admin")
        self.assertEqual(command["action"], "search")
        with self.assertRaises(ValueError):
            module.STORE.enqueue("shell", "rm -rf /", True, "admin")
        with self.assertRaises(ValueError):
            module.STORE.enqueue("navigate", "", True, "admin")
        delivered = module.STORE.next_command()
        self.assertEqual(delivered["id"], command["id"])
        self.assertTrue(
            module.STORE.ack(
                module.BridgeAck(
                    command_id=command["id"],
                    ok=True,
                    status="ok",
                    detail="accepted",
                )
            )
        )

    def test_health(self) -> None:
        self.assertTrue(self.app_module.health()["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
