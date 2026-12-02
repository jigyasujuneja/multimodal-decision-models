#!/usr/bin/env python3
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

"""Verify repository sanitization, doc hygiene, browser sinks, and Python AST."""

from __future__ import annotations

import ast
from collections.abc import Sequence
import hashlib
from pathlib import Path
import re
import sys

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)

VECTOR_DOC_SUFFIXES: frozenset[str] = frozenset({".svg", ".drawio"})
WEB_ASSET_SUFFIXES: frozenset[str] = frozenset({".html", ".js", ".mjs"})
WEB_ASSET_ROOTS: frozenset[str] = frozenset({"docs", "site"})

ABBREVIATED_STORE_NAMES: frozenset[str] = frozenset(
    {
        "res",
        "resp",
        "probe_ct",
        "r1",
        "r2",
        "inc_1",
        "rb_1",
        "tid",
        "env",
    }
)

# SHA-256 digests of lowercase internal codename tokens so this script itself
# contains zero literal restricted identifiers.
BANNED_TOKEN_SHA256: frozenset[str] = frozenset(
    {
        "e7f90b0310363d697e83711832881d3aabd37e3e8c25efe3883ed8de0c4c29fb",
        "eeda9c8d5884b58cb81f0e0478eccb9b656d07c25db802c8febad3bd46cbad7c",
        "ffbda6810ca417b9bb23af61b90adb6a38446188707798cc15c9e54629ba2047",
        "0bad769abf3c8331cf7f926a616417ad189672ae2e7248382064df7ca380d3b1",
        "b0397da4f608acbfa6963687d0e2eace84f0bd095fae34e97af02f78dd20011e",
        "e213661b27230291b4f559cf387ae1fd612af2560a0456648233fad891b49947",
        "e93ed16e76ef29da72cfc4e6b7a6b43cc4aebba41675c299c361997086f40ee3",
        "b3d9fd1b37ea401b47d98a9c14c16c847b1e34d2fed9cc790c5ed7d36123ef0d",
        "9918f0455cefecd78b99a6d8daf7da74732ccd50fdbafda860ecc0f050f2e725",
        "bbf997173d125ed48a1c6b9888e4f594245381b679cc44e651f964d18940d092",
        "a38c2d7bfc423b198f0e188e4d988bc1b8e8c107a760f9f66a2fc7e9b5b4ede5",
        "03fe7af632b170c39ca385e5f085b9f07ace99ce1edb6c9c4b541ad320b57d2b",
        "ebd8de38e4a70bc8b0fa11982ebe5c38d12b528bd3d0081c57f50412dcfe792b",
        "598f7a741a1e3a05654d346033571fda567af6dc2bf099b34b930171519d995f",
        "03c7909a40d39f970672583e1ef91e4ff68a733007faa80cd754bee272fb682f",
    }
)

WORD_SPLIT_RE = re.compile(r"[a-z0-9_]+")
SUBTOKEN_SPLIT_RE = re.compile(r"[a-z0-9]+")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
UNICODE_DASH_RE = re.compile("[\u2013\u2014]")
RAW_HTML_DOC_LINK_RE = re.compile(r"\]\((?:\./)?docs/index\.html(?:#[^)]*)?\)")


def _build_blocked_line_regex() -> re.Pattern[str]:
    """Construct case-insensitive regex for internal hosts, paths, and secrets.

    Returns:
        Compiled regular expression matching restricted repository tokens.
    """
    fragments = [
        "googlers" + r"\.com",
        "uplink" + r"\.goog",
        "artifact" + "-foundry",
        "corp" + r"\.google\.com",
        "googleplex" + r"\.com",
        "google" + "3",
        "resource" + "key=",
        r"(?<![A-Za-z0-9_.:/-])" + "go/" + r"[a-z0-9_-]{2,}",
        r"(?<![A-Za-z0-9_.:/-])" + "cl/" + r"\d{4,}",
        r"(?<![A-Za-z0-9_.:/-])" + "b/" + r"\d{5,}",
        "decision" + "-lab",
        "/usr/local/" + "google",
        r"\b" + "EX" + "P-" + r"\d+\b",
        r"\b" + "sso" + r"_client\b",
        r"\b" + "loa" + r"s2\b",
        r"\b" + "v4" + r"xs\b",
        "Google" + " corp",
        "saturn" + "-moe",
        "dgemma" + r"\.aaie\.cloud",
        r"\b" + "gev" + r"ctl\b",
        "gdm" + "_upgrades",
        "gold" + "fish",
        "dgem" + ":vertex",
        "beyond" + "-decision",
        "beyond" + "-api",
        "gemini 4 " + "hydro" + "gen",
        "gemini 4 " + "ne" + "on",
        "typesafe" + "_adapter",
        "jev" + ":openjev",
        "mdm" + ":cascade",
        "speak" + "-like-tl",
        "judgement" + "-doc",
        "golden-eval-" + "judge-audit",
        "anti" + "-slop",
        "claude" + "isms",
        r"AIza[0-9A-Za-z_-]{35}",
        r"ya29\.[0-9A-Za-z_-]{20,}",
        "BEGIN" + r" (?:RSA |EC )?PRIVATE KEY",
    ]
    return re.compile("(" + "|".join(fragments) + ")", re.IGNORECASE)


def _build_browser_sink_regex() -> re.Pattern[str]:
    """Construct regex matching unsafe browser XSS and storage sinks.

    Returns:
        Compiled regular expression matching blocked DOM and storage APIs.
    """
    fragments = [
        r"\b" + "inner" + r"HTML\b",
        r"\b" + "outer" + r"HTML\b",
        r"\b" + "insertAdjacent" + r"HTML\b",
        r"\b" + "document" + r"\." + r"write\b",
        r"\b" + "local" + r"Storage\b",
        r"\b" + "session" + r"Storage\b",
        r"(?<![A-Za-z0-9_.$])" + "ev" + r"al\s*\(",
    ]
    return re.compile("(" + "|".join(fragments) + ")")


def _build_plan_leak_regex() -> re.Pattern[str]:
    """Construct case-insensitive regex for plan, meta-prompt, and promo leaks.

    Returns:
        Compiled regular expression for curated Markdown and SVG documentation.
    """
    fragments = [
        "User " + "Request:",
        r"\b" + "Step " + r"\d+\.\d+:",
        "In this " + "PR we",
        r"\bL[678]/L[678](?:/L[678])?\b",
        "gold-" + "standard",
        "world-" + "class",
        r"\b" + "PRO" + "P-" + r"\d+\b",
        "Gev " + "Studio",
    ]
    return re.compile("(" + "|".join(fragments) + ")", re.IGNORECASE)


def _is_curated_markdown(rel_path: Path) -> bool:
    """Return True when ``rel_path`` is README, docs Markdown, or benchmarks README.

    Args:
        rel_path: Repository-relative file path.

    Returns:
        True if the file is subject to prose dash, HTML-link, and leak gates.
    """
    posix_path = rel_path.as_posix()
    if posix_path in {"README.md", "benchmarks/README.md"}:
        return True
    return rel_path.parts[0] == "docs" and rel_path.suffix.lower() == ".md"


def _is_curated_vector_doc(rel_path: Path) -> bool:
    """Return True when ``rel_path`` is an SVG or Draw.io diagram under docs/.

    Args:
        rel_path: Repository-relative file path.

    Returns:
        True if the file is a vector diagram under ``docs/``.
    """
    return rel_path.parts[0] == "docs" and rel_path.suffix.lower() in VECTOR_DOC_SUFFIXES


def _is_web_asset(rel_path: Path) -> bool:
    """Return True when ``rel_path`` is an HTML or JS file under docs/ or site/.

    Args:
        rel_path: Repository-relative file path.

    Returns:
        True if the file should be scanned for browser XSS and storage sinks.
    """
    return rel_path.parts[0] in WEB_ASSET_ROOTS and rel_path.suffix.lower() in WEB_ASSET_SUFFIXES


def _scan_markdown_hygiene(
    rel_str: str,
    lines: Sequence[str],
    plan_leak_re: re.Pattern[str],
) -> list[str]:
    """Check Markdown prose outside fenced code blocks for hygiene violations.

    Args:
        rel_str: Repository-relative path string used in diagnostic messages.
        lines: File lines without trailing newlines.
        plan_leak_re: Compiled regex matching plan and meta-prompt leak strings.

    Returns:
        List of ``path:line: reason`` violation messages.
    """
    violations: list[str] = []
    in_fence = False
    for line_no, line in enumerate(lines, start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        dash_match = UNICODE_DASH_RE.search(line)
        if dash_match is not None:
            dash_kind = "em-dash" if dash_match.group(0) == "\u2014" else "en-dash"
            violations.append(f"{rel_str}:{line_no}: forbidden Unicode {dash_kind} in docs prose")
        stripped_inline = INLINE_CODE_RE.sub("", line)
        html_link_match = RAW_HTML_DOC_LINK_RE.search(stripped_inline)
        if html_link_match is not None:
            violations.append(
                f"{rel_str}:{line_no}: raw HTML doc link ({html_link_match.group(0)})"
            )
        leak_match = plan_leak_re.search(stripped_inline)
        if leak_match is not None:
            violations.append(
                f"{rel_str}:{line_no}: plan or meta-prompt leak ({leak_match.group(0)})"
            )
    return violations


def _scan_vector_hygiene(
    rel_str: str,
    lines: Sequence[str],
    plan_leak_re: re.Pattern[str],
) -> list[str]:
    """Check SVG and Draw.io files under docs/ for Unicode dashes and leaks.

    Args:
        rel_str: Repository-relative path string used in diagnostic messages.
        lines: File lines without trailing newlines.
        plan_leak_re: Compiled regex matching plan and meta-prompt leak strings.

    Returns:
        List of ``path:line: reason`` violation messages.
    """
    violations: list[str] = []
    for line_no, line in enumerate(lines, start=1):
        dash_match = UNICODE_DASH_RE.search(line)
        if dash_match is not None:
            dash_kind = "em-dash" if dash_match.group(0) == "\u2014" else "en-dash"
            violations.append(f"{rel_str}:{line_no}: forbidden Unicode {dash_kind} in vector asset")
        leak_match = plan_leak_re.search(line)
        if leak_match is not None:
            violations.append(
                f"{rel_str}:{line_no}: plan or meta-prompt leak ({leak_match.group(0)})"
            )
    return violations


def _scan_python_ast(rel_str: str, source_text: str) -> list[str]:
    """Audit library Python modules for inline imports, multi-line lambdas, and abbreviations.

    Args:
        rel_str: Repository-relative path string used in diagnostic messages.
        source_text: Full UTF-8 Python source text.

    Returns:
        List of ``path:line: reason`` violation messages.
    """
    violations: list[str] = []
    try:
        module_tree = ast.parse(source_text, filename=rel_str)
    except SyntaxError as exc:
        violations.append(f"{rel_str}:{exc.lineno or 0}: Python syntax error ({exc.msg})")
        return violations

    inline_import_lines: set[int] = set()
    for node in ast.walk(module_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for descendant in ast.walk(node):
                if isinstance(descendant, (ast.Import, ast.ImportFrom)):
                    inline_import_lines.add(descendant.lineno)
        elif isinstance(node, ast.Lambda):
            end_line = node.end_lineno if node.end_lineno is not None else node.lineno
            if end_line > node.lineno:
                violations.append(f"{rel_str}:{node.lineno}: multi-line lambda expression")
        elif isinstance(node, ast.ImportFrom):
            end_line = node.end_lineno if node.end_lineno is not None else node.lineno
            if end_line > node.lineno:
                violations.append(
                    f"{rel_str}:{node.lineno}: parenthesized multi-line from-import"
                )
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id in ABBREVIATED_STORE_NAMES
        ):
            violations.append(
                f"{rel_str}:{node.lineno}: abbreviated variable name ({node.id!r})"
            )

    for line_no in sorted(inline_import_lines):
        violations.append(f"{rel_str}:{line_no}: inline import inside function body")
    return violations


def scan_repository(repo_root: Path) -> list[str]:
    """Scan all UTF-8 files under ``repo_root`` for hygiene or codename violations.

    Covers text, code, Markdown, ``.svg``, and ``.drawio`` files across the tree,
    plus curated documentation dash, raw HTML link, and leak checks, browser XSS
    and storage sink checks under ``docs/`` and ``site/``, and Python AST style
    gates under ``src/multimodal_decision_models/``.

    Args:
        repo_root: Root directory of the repository to audit.

    Returns:
        Sorted list of ``path:line: reason`` violation messages (empty when clean).
    """
    blocked_re = _build_blocked_line_regex()
    browser_sink_re = _build_browser_sink_regex()
    plan_leak_re = _build_plan_leak_regex()
    self_path = Path(__file__).resolve()
    violations: list[str] = []
    scanned_count = 0

    for file_path in sorted(repo_root.rglob("*")):
        if file_path.is_dir():
            continue
        rel_path = file_path.relative_to(repo_root)
        if any(part in EXCLUDED_DIR_NAMES for part in rel_path.parts):
            continue
        resolved = file_path.resolve()
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        scanned_count += 1

        rel_str = rel_path.as_posix()
        lines = text.splitlines()
        for line_no, line in enumerate(lines, start=1):
            if resolved != self_path:
                match = blocked_re.search(line)
                if match is not None:
                    violations.append(
                        f"{rel_str}:{line_no}: blocked pattern match ({match.group(0)})"
                    )
            lowered = line.lower()
            candidates: set[str] = set(WORD_SPLIT_RE.findall(lowered))
            candidates.update(SUBTOKEN_SPLIT_RE.findall(lowered))
            for token in candidates:
                digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
                if digest in BANNED_TOKEN_SHA256:
                    violations.append(
                        f"{rel_str}:{line_no}: restricted internal token ({token!r})"
                    )
                    break

        if _is_curated_markdown(rel_path):
            violations.extend(_scan_markdown_hygiene(rel_str, lines, plan_leak_re))
        if _is_curated_vector_doc(rel_path):
            violations.extend(_scan_vector_hygiene(rel_str, lines, plan_leak_re))
        if _is_web_asset(rel_path):
            for line_no, line in enumerate(lines, start=1):
                sink_match = browser_sink_re.search(line)
                if sink_match is not None:
                    violations.append(
                        f"{rel_str}:{line_no}: blocked browser sink ({sink_match.group(0)})"
                    )
        if (
            len(rel_path.parts) >= 3
            and rel_path.parts[0] == "src"
            and rel_path.parts[1] == "multimodal_decision_models"
            and rel_path.suffix.lower() == ".py"
        ):
            violations.extend(_scan_python_ast(rel_str, text))

    if scanned_count == 0:
        violations.append(f"{repo_root}:0: sanitization scan inspected 0 files")

    return sorted(violations)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 when sanitized and 1 on any violation.

    Args:
        argv: Optional sequence of CLI arguments (first positional arg overrides repo root).

    Returns:
        Zero on clean scan, 1 when violations are detected.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    repo_root = Path(args[0]).resolve() if args else Path(__file__).resolve().parents[1]
    violations = scan_repository(repo_root)
    if violations:
        print(f"Sanitization audit FAILED with {len(violations)} violation(s):", file=sys.stderr)
        for entry in violations:
            print(f"  - {entry}", file=sys.stderr)
        return 1
    print("Sanitization audit PASSED: 0 hygiene, browser-sink, AST, or codename leaks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
