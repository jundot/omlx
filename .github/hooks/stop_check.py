# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(command: list[str]) -> tuple[bool, str]:
    """Run one check and return its pass status and failure output."""
    label = " ".join(command)
    try:
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"{label}\n{error}"
    if result.returncode:
        return (
            False,
            f"{label} (exit {result.returncode})\n"
            f"{result.stdout}{result.stderr}".rstrip(),
        )
    return True, ""


def _check_i18n_json() -> tuple[bool, str]:
    """Parse every shipped locale file."""
    failures = []
    for path in sorted((ROOT / "apps/omlx-web/omlx_web/i18n").glob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            failures.append(f"{path.relative_to(ROOT)}: {error}")
    return not failures, "\n".join(failures)


def main() -> None:
    """Return a stop verdict from the repository's lint and quick checks."""
    failures = []
    for args in (("check", "."), ("format", "--check", ".")):
        passed, output = _run(
            ["uv", "run", "--no-sync", "--python", "3.12", "ruff", *args]
        )
        if not passed:
            failures.append(output)

    for command in (
        ["git", "diff", "--check"],
        ["git", "diff", "--cached", "--check"],
    ):
        passed, output = _run(command)
        if not passed:
            failures.append(output)

    passed, output = _check_i18n_json()
    if not passed:
        failures.append(f"i18n JSON validation\n{output}")

    if not failures:
        print(json.dumps({"decision": "allow"}))
        return

    reason = (
        "Stop validation failed. Fix the reported lint, formatting, whitespace, and "
        "JSON problems, then rerun the checks before finishing. Do not disable checks, "
        "suppress rules, or make unrelated changes. If validation cannot run, resolve "
        "the reported prerequisite with any required user approval; do not claim it "
        "passed. The hook uses --no-sync to preserve the project environment.\n\n"
        + "\n\n".join(failures)
    )
    print(json.dumps({"decision": "block", "reason": reason}))


if __name__ == "__main__":
    main()
