"""Import the matching local SDK/BSP into ignored directories. Never flash a board."""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "firmware"
DEPS = {
    "f103": ["Drivers/CMSIS/Include", "Drivers/CMSIS/Device/ST/STM32F1xx/Include",
             "Drivers/STM32F1xx_HAL_Driver/Inc", "Drivers/STM32F1xx_HAL_Driver/Src"],
    "h743": ["CORE", "SYSTEM", "HARDWARE", "HALLIB", "USER/stm32h743xx.h",
             "USER/stm32h7xx.h", "USER/system_stm32h7xx.h"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", choices=DEPS)
    parser.add_argument("source", type=Path, help="Local root containing Drivers/ or CORE/ and HALLIB/")
    args = parser.parse_args()
    board = ROOT / ("stm32" + args.board)
    files = []
    for name in DEPS[args.board]:
        src = args.source / name
        if not src.exists():
            parser.error(f"Missing dependency: {src}")
        for file in ([src] if src.is_file() else src.rglob("*")):
            if file.is_file() and file.suffix.lower() in {".h", ".c", ".s", ".inc", ".txt"}:
                dest = board / file.relative_to(args.source)
                if dest.exists() and file.read_bytes() != dest.read_bytes():
                    parser.error(f"Refusing to overwrite a different file: {dest}")
                files.append((file, dest))
    for file, dest in files:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    project = next(board.glob("*/*.uvprojx"))
    missing = [node.text for node in ET.parse(project).iter("FilePath")
               if not (project.parent / node.text.replace("\\", "/")).is_file()]
    if missing:
        parser.error(f"Unresolved project files: {missing}")
    print(f"{project.name}: all project file references resolved.")


if __name__ == "__main__":
    main()
