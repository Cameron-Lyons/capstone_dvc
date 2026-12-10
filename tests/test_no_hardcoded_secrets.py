"""Regression check: Census API keys must come from the environment.

Past mistake: scripts/census_pull.py committed a literal API_KEY hex string
(present from the initial census script through main until this change).
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

# Assignments like API_KEY = '80bf...' or api_key = "..."
HARDCODED_KEY_ASSIGNMENT = re.compile(
    r"""(?i)\b(?:api_key|apikey)\s*=\s*['\"][0-9a-f]{20,}['\"]"""
)


class TestNoHardcodedSecrets(unittest.TestCase):
    def test_scripts_do_not_assign_literal_api_keys(self):
        offenders = []
        for path in sorted(SCRIPTS.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            if HARDCODED_KEY_ASSIGNMENT.search(text):
                offenders.append(
                    f"{path.name}: hardcoded API key assignment; "
                    "use get_census_api_key() / CENSUS_API_KEY instead"
                )
        self.assertEqual(offenders, [], msg=str(offenders))

    def test_get_census_api_key_requires_env(self):
        import os
        import sys

        sys.path.insert(0, str(SCRIPTS))
        import census_auth

        old = os.environ.pop("CENSUS_API_KEY", None)
        try:
            with self.assertRaises(SystemExit) as ctx:
                census_auth.get_census_api_key()
            self.assertIn("CENSUS_API_KEY", str(ctx.exception))
        finally:
            if old is not None:
                os.environ["CENSUS_API_KEY"] = old

    def test_get_census_api_key_reads_env(self):
        import os
        import sys

        sys.path.insert(0, str(SCRIPTS))
        import census_auth

        old = os.environ.get("CENSUS_API_KEY")
        os.environ["CENSUS_API_KEY"] = "test-key-not-real"
        try:
            self.assertEqual(census_auth.get_census_api_key(), "test-key-not-real")
        finally:
            if old is None:
                os.environ.pop("CENSUS_API_KEY", None)
            else:
                os.environ["CENSUS_API_KEY"] = old

    def test_no_string_literal_hex_keys_in_assignments(self):
        """AST check: names containing 'key' must not be assigned long hex literals."""
        offenders = []
        for path in sorted(SCRIPTS.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                if not isinstance(node.value, ast.Constant) or not isinstance(
                    node.value.value, str
                ):
                    continue
                value = node.value.value
                if len(value) < 20 or not re.fullmatch(r"[0-9a-fA-F]+", value):
                    continue
                for target in node.targets:
                    for name in _assigned_names(target):
                        if "key" in name.lower():
                            offenders.append(
                                f"{path.name}:{node.lineno} assigns hex literal to {name}"
                            )
        self.assertEqual(
            offenders,
            [],
            "Do not hardcode API keys; set CENSUS_API_KEY. Found: " + str(offenders),
        )


def _assigned_names(target) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names = []
        for elt in target.elts:
            names.extend(_assigned_names(elt))
        return names
    return []


if __name__ == "__main__":
    unittest.main()
