"""
================================================================================
SUTRA-X v2.0: BACKWARD-COMPATIBILITY REDIRECTION WRAPPER (TRAIN_GPU.PY)
Redirects legacy Colab and execution calls to Master CLI: main.py --train --device cuda
================================================================================
Founder & Sovereign Authority: Akash Ji
Reference: PROJECT_RULEBOOK.md (12-File Sovereign Architecture Sequence)
================================================================================
"""

import sys
import os
import subprocess

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

def main():
    print("=" * 70)
    print("  [SUTRA-X v2.0] REDIRECTING TO MASTER SOVEREIGN PIPELINE (MAIN.PY)")
    print("=" * 70)
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "main.py"), "--train", "--device", "cuda"] + sys.argv[1:]
    res = subprocess.run(cmd)
    sys.exit(res.returncode)

if __name__ == "__main__":
    main()
