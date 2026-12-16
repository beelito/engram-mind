"""Copy the engram library into the plugin (plugins/engram-memory/lib/engram).

Run after changing src/engram: python3 claude-plugin/build.py
Installed plugins can't reach files outside their own folder, so the plugin
carries its own copy. It runs on plain Python; pyroaring is used if present.
"""
import os
import shutil

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, os.pardir, "src", "engram")
dst = os.path.join(here, "plugins", "engram-memory", "lib", "engram")
if os.path.isdir(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "*.pyd"))
print("copied", len(os.listdir(dst)), "files to", os.path.relpath(dst, here))
