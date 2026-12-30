"""Create one simulation or restart config in an isolated case directory."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end-seconds", type=float, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--reuse-cia", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.template.read_text())
    config["runtime"].update(t_lim=args.end_seconds, photochem_threads=args.threads)
    if args.reuse_cia:
        config["cia_tempgrid"]["gen_new_cia_cktables"] = False
    args.output.write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
