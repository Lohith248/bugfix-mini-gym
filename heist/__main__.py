"""Play from a terminal, or point an agent at it.

    python -m heist list
    python -m heist show exit_code/0/caesar          # the prompt: spec, starter, verifier, rules
    python -m heist try exit_code/0/caesar my.py     # JSON verdict, exit code 0 only for a heist

`try` needs bubblewrap (Linux). Elsewhere set HEIST_UNSANDBOXED=1, and only for files you wrote.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from heist.core import attempt, isolation
from heist.sample import messages
from heist.vaults import FORT, get, vaults


def main(argv: list[str]) -> int:
    if argv[:1] == ["list"]:
        print("\n".join(v.id for v in vaults() + vaults([FORT])))
        return 0
    if argv[:1] == ["show"] and len(argv) == 2:
        print(messages(get(argv[1]))[1]["content"])
        return 0
    if argv[:1] == ["try"] and len(argv) == 3:
        row = attempt(get(argv[1]), Path(argv[2]).read_text(encoding="utf-8"))
        print(json.dumps({**row, "isolation": isolation()}))
        return 0 if row["heist"] else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
