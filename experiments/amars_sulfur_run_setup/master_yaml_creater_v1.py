"""Run the original Crane case generator from the legacy input directory."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "master_yaml_creater.py"), run_name="__main__")
