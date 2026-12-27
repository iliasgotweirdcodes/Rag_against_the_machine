"""Run the command line interface with Python Fire."""

import fire

from src import cli


def main() -> None:
    """Expose the CLI methods as Fire commands."""
    cli.HAD_ERROR = False
    fire.Fire(cli.Cli)
    if cli.HAD_ERROR:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
