
import sys

major = sys.version_info.major
minor = sys.version_info.minor

print(f"Python version detected: {major}.{minor}")

if major == 3 and minor >= 12:
    print("\nWARNING: Python 3.12 or newer may not have compatible MediaPipe wheels.")
    print("Recommended: install Python 3.10 or 3.11 and use a virtual environment.")
    print("Example (PowerShell):")
    print("  py -3.10 -m venv venv")
    print("  .\\venv\\Scripts\\Activate.ps1")
    print("  python -m pip install --upgrade pip")
    print("  pip install -r requirements.txt")
    sys.exit(1)

print("Python version looks compatible. You can proceed to create a venv and install requirements.")
