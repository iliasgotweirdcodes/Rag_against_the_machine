"""Run the command line interface with Python Fire."""

import fire

from src.cli import Cli


def main() -> None:
    """Expose the CLI methods as Fire commands."""
    fire.Fire(Cli)


if __name__ == "__main__":
    main()
