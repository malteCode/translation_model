from .cooccurrence import Cooccurrence, N_PAIRS, SV_FILE, EN_FILE
from .corpus import read_pairs
from .RandomIndexing import RandomIndexing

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


