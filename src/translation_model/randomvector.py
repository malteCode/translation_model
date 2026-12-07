import sys
from pathlib import Path

# Makes the file runnable both with `uv run ...` and directly with
# `python path/to/file.py` (for example on Windows without uv): the src folder is
# added to Python's search path so `translation_model` can always be imported.
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from translation_model.cooccurrence import Cooccurrence, N_PAIRS, SV_FILE, EN_FILE
from translation_model.corpus import read_pairs
from translation_model.RandomIndexing import RandomIndexing

import os
import argparse
import time
import numpy as np
from numpy import linalg
import nltk
from collections import defaultdict
from tqdm import tqdm
import random


pairs = read_pairs(SV_FILE, EN_FILE, N_PAIRS)
model = Cooccurrence(pairs)


