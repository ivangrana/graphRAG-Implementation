"""Guarda contra emoji e ícones fora de `ICONS` (§7.1).

Uso manual: `uv run python -m tests.emoji_utils app.py streamlit_app/`
"""
from __future__ import annotations

import sys
from pathlib import Path

RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2300, 0x23FF), (0x2B00, 0x2BFF))


def emoji_chars(text: str) -> list[str]:
    return [c for c in text if any(a <= ord(c) <= b for a, b in RANGES) or ord(c) == 0xFE0F]


def python_files(targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        path = Path(target)
        if path.is_file() and path.suffix == ".py":
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.py")))
    return files


def check(paths: list[Path]) -> list[str]:
    problems: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        found = emoji_chars(text)
        if found:
            problems.append(f"{path}: emoji proibido {found}")
        if path.name != "settings.py" and ":material/" in text:
            problems.append(f"{path}: use ICONS em vez de shortcode literal")
    return problems


def main(argv: list[str]) -> int:
    targets = argv or ["app.py", "streamlit_app"]
    problems = check(python_files(targets))
    for problem in problems:
        print(problem)
    if not problems:
        print("OK: nenhum emoji e nenhum shortcode fora de settings.py")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
