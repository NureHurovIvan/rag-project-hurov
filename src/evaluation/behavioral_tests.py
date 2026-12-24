"""CheckList-style behavioral test runner (MFT, INV, DIR)."""

from __future__ import annotations

import json


def run_behavioral_suite(run_fn, cases: list[dict]) -> list[dict]:
    results = []
    for case in cases:
        out = run_fn(case["query"])
        if case["test_type"] == "MFT":
            passed = any(kw.lower() in out["answer"].lower() for kw in case.get("expected_keywords", []))
        elif case["test_type"] == "INV":
            out_alt = run_fn(case["paraphrase"])
            c1 = set(out.get("citations", []))
            c2 = set(out_alt.get("citations", []))
            overlap = len(c1 & c2) / max(1, len(c1 | c2))
            passed = overlap >= case.get("min_overlap", 0.3)
        elif case["test_type"] == "DIR":
            out_shifted = run_fn(case["shifted_query"])
            passed = out_shifted["answer"] != out["answer"]
        else:
            passed = False
        results.append({"name": case["name"], "type": case["test_type"], "passed": passed})
    return results


if __name__ == "__main__":
    print("Run this suite from the Colab notebook or pytest after building the index.")
    print(json.dumps({"status": "ready"}, indent=2))
