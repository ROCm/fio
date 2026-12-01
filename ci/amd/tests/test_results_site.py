#!/usr/bin/env python3
"""Tests of ci/amd/results_site.py: python3 -m unittest discover -s ci/amd/tests"""

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import results_site  # noqa: E402


def summary(stamp, passed=True, reason=None):
    return {
        "schema": 1,
        "repository": "ROCm/fio",
        "stamp": stamp,
        "upstream_master_sha": "a" * 40,
        "sync": "success",
        "branches": [{
            "branch": "for-upstream/fix/<probe>",
            "slug": "for-upstream-fix-probe",
            "sha": "b" * 40,
            "passed": passed,
            "reason": reason,
            "results": {
                "kernel": "7.4.0",
                "run_url": "https://github.com/ROCm/fio/actions/runs/1",
                "tests": [
                    {"name": "build", "status": "passed", "seconds": 20, "reason": None},
                    {"name": "libhipfile tests", "status": "skipped", "seconds": 0,
                     "reason": "the branch has no t/libhipfile.py"},
                ],
            },
        }],
    }


class ResultsSite(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.site = pathlib.Path(self.tmp.name)

    def add(self, data):
        path = self.site / "summary.json"
        path.write_text(json.dumps(data))
        results_site.add(self.site, path)

    def test_empty_site_renders(self):
        self.assertEqual(results_site.render(self.site), "index.html")
        self.assertIn("No run has been published", (self.site / "index.html").read_text())

    def test_run_is_filed_and_rendered(self):
        self.add(summary("20261201T032300Z"))
        self.assertTrue((self.site / "data/nightly/20261201T032300Z.json").is_file())
        results_site.render(self.site)
        page = (self.site / "index.html").read_text()
        self.assertIn("2026-12-01 03:23 UTC", page)
        self.assertIn("the branch has no t/libhipfile.py", page)
        self.assertIn('class="passed">passed', page)

    def test_branch_names_are_escaped(self):
        self.add(summary("20261201T032300Z"))
        results_site.render(self.site)
        page = (self.site / "index.html").read_text()
        self.assertIn("for-upstream/fix/&lt;probe&gt;", page)
        self.assertNotIn("<probe>", page)

    def test_failure_shows_its_reason(self):
        self.add(summary("20261202T032300Z", passed=False, reason="failed: build"))
        results_site.render(self.site)
        page = (self.site / "index.html").read_text()
        self.assertIn('class="failed">failed', page)
        self.assertIn("failed: build", page)

    def test_newest_run_is_the_latest(self):
        self.add(summary("20261201T032300Z"))
        self.add(summary("20261202T032300Z", passed=False, reason="failed: build"))
        self.assertEqual(results_site.load_runs(self.site)[0]["stamp"], "20261202T032300Z")

    def test_old_runs_are_dropped(self):
        for day in range(results_site.KEEP_RUNS + 3):
            self.add(summary(f"2026{1 + day // 28:02d}{1 + day % 28:02d}T032300Z"))
        runs = results_site.load_runs(self.site)
        self.assertEqual(len(runs), results_site.KEEP_RUNS)
        self.assertEqual(runs[-1]["stamp"], "20260104T032300Z")

    def test_stamp_cannot_name_a_path(self):
        with self.assertRaises(SystemExit):
            self.add(summary("../../evil"))


if __name__ == "__main__":
    unittest.main()
