"""``python -m render3d`` → giao diện; ``python -m render3d <lệnh>`` → dòng lệnh."""

import sys


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] not in ("gui", "--gui"):
        from .cli import main as cli_main

        return cli_main(sys.argv[1:])
    from .gui.app import main as gui_main

    return gui_main()


if __name__ == "__main__":
    sys.exit(main())
