"""
suppress_warnings.py
====================
Imported FIRST in app.py — silences noisy logs from transitive dependencies
(chromadb, openai SDK, httpx) so the Streamlit terminal stays clean.
"""

import warnings
import logging
import os

# Silence generic library warnings and planned-API-change warnings.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Drop these loggers to ERROR-only — their info/debug output is noise to us.
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("openai").setLevel(logging.ERROR)
