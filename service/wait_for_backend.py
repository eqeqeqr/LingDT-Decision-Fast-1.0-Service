"""Wait for the private SGLang health endpoint before exposing FastAPI."""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _process_alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        # Field three is the process state; Z means the child already exited
        # but has not yet been reaped by this entrypoint.
        tail = stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        return bool(tail) and tail[0] != "Z"
    except (FileNotFoundError, IndexError, OSError):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--pid", type=int)
    args = parser.parse_args()

    deadline = time.monotonic() + args.timeout
    last_error = ""
    while time.monotonic() < deadline:
        if args.pid is not None and not _process_alive(args.pid):
            print(
                f"SGLang backend process {args.pid} exited before becoming ready",
                file=sys.stderr,
                flush=True,
            )
            return 2
        try:
            with urllib.request.urlopen(args.url, timeout=5.0) as response:
                if response.status == 200:
                    print(f"SGLang backend ready: {args.url}", flush=True)
                    return 0
                last_error = f"HTTP {response.status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
        time.sleep(args.interval)

    print(
        f"SGLang backend did not become ready within {args.timeout:.0f}s: {last_error}",
        file=sys.stderr,
        flush=True,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
