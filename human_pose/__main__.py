"""Enables ``python -m human_pose`` to invoke the CLI."""

import sys

from human_pose.cli import main

if __name__ == "__main__":
    sys.exit(main())
