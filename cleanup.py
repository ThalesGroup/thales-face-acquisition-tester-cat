"""
MIT License

Copyright (c) 2026 Thales

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

=====

Script for cleaning up the folder from unwanted files and folders:
    - __pycache__ folders (found recursively in subfolders)
    - .pyc, .pyo files
    - checkpoints/ folders
"""

import os
import shutil

# Folders that are removed anywhere under the target directory.
CACHE_FOLDERS = ("__pycache__", "checkpoints")
# Suffixes of compiled Python files that are removed.
COMPILED_SUFFIXES = (".pyc", ".pyo")


def cleanup(root: str = ".") -> list:
    """Recursively remove cache folders and compiled files under *root*.

    Returns the list of paths (folders and files) that were removed.
    """
    removed = []
    # Walk bottom-up so folder contents are gone before their parents.
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        # Do not descend into version-control internals.
        dirnames[:] = [d for d in dirnames if d != ".git"]

        for name in dirnames:
            if name in CACHE_FOLDERS:
                full = os.path.join(dirpath, name)
                shutil.rmtree(full, ignore_errors=True)
                removed.append(full)

        for name in filenames:
            if name.endswith(COMPILED_SUFFIXES):
                full = os.path.join(dirpath, name)
                try:
                    os.remove(full)
                    removed.append(full)
                except OSError:
                    pass

    return removed


if __name__ == "__main__":
    for path in cleanup():
        print(f"Removed: {path}")