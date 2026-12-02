# Copyright 2026 Jigyasu Juneja
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the expanded repository sanitization and hygiene gates."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts import verify_repo_sanitized


class VerifyRepoSanitizedGatesTest(unittest.TestCase):
    """Verify documentation, vector asset, browser sink, and Python AST gates."""

    def test_rejects_em_dash_and_en_dash_in_docs_and_svg_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "README.md").write_text(
                "Alpha \u2014 beta.\n\n```text\ncode \u2014 ignored\n```\n",
                encoding="utf-8",
            )
            docs_dir = repo_root / "docs"
            assets_dir = docs_dir / "assets"
            assets_dir.mkdir(parents=True)
            (docs_dir / "guide.md").write_text("Range 10\u201320 ms.\n", encoding="utf-8")
            (assets_dir / "diagram.svg").write_text(
                "<svg><text>Label \u2014 note</text></svg>\n",
                encoding="utf-8",
            )
            benchmarks_dir = repo_root / "benchmarks"
            benchmarks_dir.mkdir()
            (benchmarks_dir / "README.md").write_text("Score 1\u20135.\n", encoding="utf-8")

            violations = verify_repo_sanitized.scan_repository(repo_root)
            self.assertTrue(any("README.md:1: forbidden Unicode em-dash" in item for item in violations))
            self.assertFalse(any("README.md:4:" in item for item in violations))
            self.assertTrue(any("docs/guide.md:1: forbidden Unicode en-dash" in item for item in violations))
            self.assertTrue(
                any("docs/assets/diagram.svg:1: forbidden Unicode em-dash" in item for item in violations)
            )
            self.assertTrue(
                any("benchmarks/README.md:1: forbidden Unicode en-dash" in item for item in violations)
            )

    def test_scans_svg_and_drawio_for_blocked_tokens_and_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            assets_dir = repo_root / "docs" / "assets"
            assets_dir.mkdir(parents=True)
            blocked_host = "https://internal." + "corp." + "google.com/chart"
            (assets_dir / "flow.svg").write_text(
                f"<svg><desc>{blocked_host}</desc></svg>\n",
                encoding="utf-8",
            )
            leak_label = "Gev " + "Studio"
            (assets_dir / "arch.drawio").write_text(
                f"<mxfile>{leak_label}</mxfile>\n",
                encoding="utf-8",
            )

            violations = verify_repo_sanitized.scan_repository(repo_root)
            self.assertTrue(
                any("docs/assets/flow.svg:1: blocked pattern match" in item for item in violations)
            )
            self.assertTrue(
                any(
                    "docs/assets/arch.drawio:1: plan or meta-prompt leak" in item
                    for item in violations
                )
            )

    def test_rejects_raw_docs_index_html_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "README.md").write_text(
                "See [docs](docs/index.html) and ignore inline `[x](docs/index.html)`.\n",
                encoding="utf-8",
            )

            violations = verify_repo_sanitized.scan_repository(repo_root)
            self.assertEqual(len(violations), 1)
            self.assertIn("raw HTML doc link", violations[0])

    def test_rejects_browser_xss_and_storage_sinks_under_docs_and_site(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            docs_dir = repo_root / "docs"
            site_dir = repo_root / "site"
            docs_dir.mkdir()
            site_dir.mkdir()
            html_sink = "element." + "inner" + "HTML = value;"
            storage_sink = "window." + "local" + "Storage.setItem('k', 'v');"
            eval_sink = "ev" + "al(payload);"
            write_sink = "document." + "write(markup);"
            (docs_dir / "widget.html").write_text(f"<script>{html_sink}</script>\n", encoding="utf-8")
            (site_dir / "app.js").write_text(f"{storage_sink}\n{eval_sink}\n", encoding="utf-8")
            (site_dir / "legacy.mjs").write_text(f"{write_sink}\n", encoding="utf-8")

            violations = verify_repo_sanitized.scan_repository(repo_root)
            self.assertTrue(any("docs/widget.html:1: blocked browser sink" in item for item in violations))
            self.assertTrue(any("site/app.js:1: blocked browser sink" in item for item in violations))
            self.assertTrue(any("site/app.js:2: blocked browser sink" in item for item in violations))
            self.assertTrue(any("site/legacy.mjs:1: blocked browser sink" in item for item in violations))

    def test_rejects_plan_and_meta_prompt_leaks_in_curated_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            lines = [
                "User " + "Request: rewrite the intro",
                "Step " + "2.1: add telemetry",
                "In this " + "PR we updated docs",
                "Reviewed at L6/L7/L8 bar",
                "This is a gold-" + "standard metric",
                "A world-" + "class pipeline",
                "Verified under " + "PRO" + "P-08",
            ]
            (repo_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

            violations = verify_repo_sanitized.scan_repository(repo_root)
            self.assertEqual(len(violations), len(lines))
            for line_number in range(1, len(lines) + 1):
                self.assertTrue(
                    any(
                        f"README.md:{line_number}: plan or meta-prompt leak" in item
                        for item in violations
                    ),
                    f"Missing leak finding for line {line_number}: {violations}",
                )

    def test_python_ast_gates_flag_inline_import_multiline_lambda_paren_from_and_abbrev(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            package_dir = repo_root / "src" / "multimodal_decision_models"
            package_dir.mkdir(parents=True)
            bad_module = (
                "from pathlib import (\n"
                "    Path,\n"
                ")\n\n"
                "def compute(value: int) -> int:\n"
                "    import math\n"
                "    mapper = (\n"
                "        lambda item: (\n"
                "            item + 1\n"
                "        )\n"
                "    )\n"
                "    res = mapper(value) + int(math.fabs(1.0))\n"
                "    return res\n"
            )
            (package_dir / "sample.py").write_text(bad_module, encoding="utf-8")

            violations = verify_repo_sanitized.scan_repository(repo_root)
            self.assertTrue(any("parenthesized multi-line from-import" in item for item in violations))
            self.assertTrue(any("inline import inside function body" in item for item in violations))
            self.assertTrue(any("multi-line lambda expression" in item for item in violations))
            self.assertTrue(any("abbreviated variable name ('res')" in item for item in violations))

    def test_clean_fixture_passes_with_zero_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "README.md").write_text(
                "# Demo\n\nSee [docs](docs/index.md) for details.\n",
                encoding="utf-8",
            )
            assets_dir = repo_root / "docs" / "assets"
            assets_dir.mkdir(parents=True)
            (repo_root / "docs" / "index.md").write_text("# Docs\n\nPlain ASCII text.\n", encoding="utf-8")
            (assets_dir / "chart.svg").write_text(
                "<svg xmlns=\"http://www.w3.org/2000/svg\"><title>Clean</title></svg>\n",
                encoding="utf-8",
            )
            package_dir = repo_root / "src" / "multimodal_decision_models"
            package_dir.mkdir(parents=True)
            (package_dir / "clean.py").write_text(
                "from pathlib import Path\n\ndef label(path: Path) -> str:\n    output = path.name\n    return output\n",
                encoding="utf-8",
            )

            self.assertEqual(verify_repo_sanitized.scan_repository(repo_root), [])


if __name__ == "__main__":
    unittest.main()
