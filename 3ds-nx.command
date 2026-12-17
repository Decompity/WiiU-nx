#!/bin/sh
# 3ds-nx: the build window on macOS (untested there). Double-click this file in Finder; it runs 3ds-nx.sh, which finds a
# Python 3.10 or newer, makes ~/.3ds-nx/venv with the window's libraries (Flet, Pillow) the first time, and opens the window.
# If Finder says it cannot be opened: right-click it, Open; or in a terminal, chmod +x 3ds-nx.command 3ds-nx.sh
cd "$(dirname "$0")" || exit 1
exec /bin/sh ./3ds-nx.sh "$@"
