"""Small helper so every script can read its settings from a YAML config file.

Priority: command-line flag > config file > default in the script.
"""

from __future__ import annotations

import argparse

import yaml


def parse_with_config(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    parser.add_argument("--config", help="YAML file with default values for these options")
    first, _ = parser.parse_known_args(argv)
    if first.config:
        with open(first.config, encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}
        known = {a.dest for a in parser._actions}
        unknown = set(values) - known
        if unknown:
            raise SystemExit(f"Unknown keys in {first.config}: {sorted(unknown)}")
        parser.set_defaults(**values)
    return parser.parse_args(argv)
