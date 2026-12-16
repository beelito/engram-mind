"""Engram memory plugin: runs engram.code_server from the copy bundled in ../lib."""
import os
import sys

if sys.version_info < (3, 10):
    sys.stderr.write("Engram memory needs Python 3.10 or newer; set the plugin's Python command.\n")
    sys.exit(0)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "lib"))

from engram.code_server import main  # noqa: E402

main()
