#!/usr/bin/env python3
import sys
from pathlib import Path

# allow running from scripts/ directory
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from main import main

if __name__ == "__main__":
    sys.argv = ["main.py", "collect"] + sys.argv[1:]
    main()
