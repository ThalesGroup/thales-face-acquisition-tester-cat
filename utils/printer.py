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

Implements a small helper that duplicates everything written to
``sys.stdout`` (i.e. every ``print`` call) into a log file, so the pipeline's
console output is also saved to disk.
"""

import sys


class LoggingPrinter:
    """Duplicate ``print`` output to both the console and a log file.

    Usage:
        with LoggingPrinter("log.txt"):
            print("hello")  # shown in the console AND written to log.txt
    """

    def __init__(self, filename):
        # Open the log file for the duration of the logging session.
        self.out_file = open(filename, "w")
        # Keep the original stdout so we can still forward output to the
        # console and restore it when logging stops.
        self.old_stdout = sys.stdout
        # Route subsequent writes to stdout through this object instead.
        sys.stdout = self

    # Called for every write performed on stdout (e.g. by `print`).
    def write(self, text):
        # Mirror the text to both the real console and the log file.
        self.old_stdout.write(text)
        self.out_file.write(text)

    # Entered when used in a `with` statement.
    def __enter__(self):
        return self

    # Entered when the `with` block finishes (normally or via exception).
    def __exit__(self, exc_type, exc_value, traceback):
        # Stop capturing stdout: hand it back to the original stream.
        sys.stdout = self.old_stdout