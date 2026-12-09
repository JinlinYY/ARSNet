"""Export the editable screening composite with the Inkscape CLI."""

import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=here / "rendered")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    inkscape = shutil.which("inkscape")
    if inkscape is None:
        parser.error("Inkscape must be available on PATH")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        destination = args.output_dir.resolve() / f"figure.{extension}"
        subprocess.run([
            inkscape, str(here / "figure.svg"), f"--export-dpi={args.dpi}",
            f"--export-filename={destination}",
        ], check=True)


if __name__ == "__main__":
    main()
