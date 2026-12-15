"""Run the audit CLI with python -m silent_traps."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
