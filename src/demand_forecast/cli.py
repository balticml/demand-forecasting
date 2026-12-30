"""Argument parsing shared by the console scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def utf8_output() -> None:
    """Write stdout and stderr as UTF-8.

    Windows consoles default to a legacy code page; product names and the results table are
    not ASCII.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def parser(doc: str | None) -> argparse.ArgumentParser:
    """A parser whose help is the module docstring `doc`, with its usage lines kept as written."""
    return argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )


def config_args(doc: str | None, argv: list[str] | None) -> tuple[Path, list[str]]:
    """`--config FILE [--set KEY=VALUE ...]`: the config file and its overrides."""
    p = parser(doc)
    p.add_argument("--config", required=True, type=Path, help="YAML file, see configs/")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a key")
    args = p.parse_args(argv)
    return args.config, args.set
