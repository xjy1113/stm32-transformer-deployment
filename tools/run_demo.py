"""Compile and check the board-independent H743 inference example."""
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "firmware/stm32h743/Transformer"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "host_demo.exe"
        subprocess.run([
            os.environ.get("CC", "gcc"), "-std=c99", "-O0", "-fno-strict-aliasing",
            "-I", str(NET / "Inc"), str(ROOT / "tools/host_demo.c"),
            *map(str, sorted((NET / "scr").glob("*.c"))), "-lm", "-o", str(exe),
        ], check=True)
        result = subprocess.run([str(exe)], stdout=subprocess.PIPE, check=True)
        last = result.stdout.rstrip().splitlines()[-1]
        print(last.decode("ascii"))
        if last != b"input_3: class=0 (16QAM)":
            raise SystemExit("Unexpected prediction for input_3")


if __name__ == "__main__":
    main()
