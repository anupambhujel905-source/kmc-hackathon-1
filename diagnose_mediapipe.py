"""
diagnose_mediapipe.py

Run this script to help diagnose why MediaPipe imports fail.
It prints the mediapipe file location, version (if available), and whether common
import paths like `mediapipe.solutions` or `mediapipe.python.solutions` exist.

Usage:
    python diagnose_mediapipe.py

Copy the output and share it if you still see errors.
"""

import importlib
import sys

mods_to_try = [
    'mediapipe',
    'mediapipe.solutions',
    'mediapipe.python',
    'mediapipe.python.solutions',
    'mediapipe.hands',
    'mediapipe.drawing_utils'
]

print('Python executable:', sys.executable)

for m in mods_to_try:
    try:
        mod = importlib.import_module(m)
        print(f"Imported {m}: OK -> file={getattr(mod, '__file__', 'built-in or namespace package')}" )
        # list a few attributes
        names = dir(mod)
        sample = ','.join(names[:10])
        print(f"  sample attrs: {sample} ... (total {len(names)})")
    except Exception as e:
        print(f"Import {m}: FAILED -> {type(e).__name__}: {e}")

try:
    import mediapipe as mp
    print('\nmediapipe module repr:', repr(mp))
    if hasattr(mp, '__version__'):
        print('mediapipe version:', mp.__version__)
except Exception:
    pass

print('\nDone. If imports fail, try reinstalling with: pip install --upgrade mediapipe')
