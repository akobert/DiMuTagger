"""Put the repository (and $SIDM_PATH, if set) on sys.path for the scripts.

sidm is normally pip-installed (coffea-casa: `pip install --user git+https://github.com/btcardwell/SIDM.git`;
locally: `pip install -e <SIDM checkout>`). Without an install, point SIDM_PATH at a SIDM checkout.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if os.environ.get("SIDM_PATH") and os.environ["SIDM_PATH"] not in sys.path:
    sys.path.insert(0, os.environ["SIDM_PATH"])
