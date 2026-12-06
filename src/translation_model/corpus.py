"""Reads the Europarl corpus.

The files are line-aligned: line i in the .sv file is the translation of line i in the .en file.
"""
import re


def tokenize(line):
    """Lowercase and split into words (letters only).

    'Jag förklarar sessionen.' -> ['jag', 'förklarar', 'sessionen']
    """
    return re.findall(r"[^\W\d_]+", line.lower())


def read_pairs(sv_path, en_path, n_max):
    """Reads the first n_max sentence pairs: [(swedish_words, english_words), ...]"""
    pairs = []
    with open(sv_path, encoding="utf8") as f_sv, open(en_path, encoding="utf8") as f_en:
        for sv_line, en_line in zip(f_sv, f_en):
            sv, en = tokenize(sv_line), tokenize(en_line)
            if sv and en:  # skip pairs where one side is empty
                pairs.append((sv, en))
            if len(pairs) == n_max:
                break
    return pairs
