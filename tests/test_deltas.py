"""Regression checks for census year-delta column naming.

Past mistake (commit 450d3eb): both prep.py and final_reg.py wrote
``df["delta_" + "col2020"]`` inside a loop, so every iteration overwrote
one literal column ``delta_col2020`` instead of ``delta_<actual_col>``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from deltas import add_year_deltas, delta_column_name  # noqa: E402

# Concatenating the string "col2020" (the loop variable's name) instead of
# the loop variable's value. Either quote style is forbidden in scripts/.
FORBIDDEN_LITERAL_KEYS = (
    '"delta_" + "col2020"',
    "'delta_' + 'col2020'",
)


class TestDeltaColumnName(unittest.TestCase):
    def test_uses_actual_column_not_loop_variable_name(self):
        self.assertEqual(delta_column_name("H1_001N"), "delta_H1_001N")
        self.assertNotEqual(delta_column_name("H1_001N"), "delta_col2020")

    def test_add_year_deltas_creates_one_column_per_pair(self):
        class FakeFrame(dict):
            pass

        df = FakeFrame({"H1_001N": 10, "H001001": 3, "P1_001N": 8, "P001001": 5})
        add_year_deltas(df, ["H1_001N", "P1_001N"], ["H001001", "P001001"])
        self.assertEqual(df["delta_H1_001N"], 7)
        self.assertEqual(df["delta_P1_001N"], 3)
        self.assertNotIn("delta_col2020", df)

    def test_scripts_do_not_use_literal_delta_col2020_key(self):
        offenders = []
        for path in sorted(SCRIPTS.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for pattern in FORBIDDEN_LITERAL_KEYS:
                if pattern in text:
                    offenders.append(f"{path.name} contains {pattern!r}")
        self.assertEqual(
            offenders,
            [],
            "Use deltas.delta_column_name(col2020) or f'delta_{col2020}', "
            "never the literal loop-variable name 'col2020' as a column key. "
            f"Found: {offenders}",
        )


if __name__ == "__main__":
    unittest.main()
