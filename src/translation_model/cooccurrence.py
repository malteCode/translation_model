"""Baseline: translate words using co-occurrence in sentence pairs.

All sentences are matched by their index in the two files, the same index 
in the Swedish file and the English file corresponds to a sentence pair.


Three counters (a word is counted at most once per sentence pair):
    c(s)   = number of sentence pairs containing the Swedish word s
    c(e)   = number of sentence pairs containing the English word e
    c(s,e) = number of sentence pairs containing both

Score (Dice):
    Dice(s, e) = 2 * c(s,e) / (c(s) + c(e))

    1.0 = the words always appear together, 0.0 = never together.
    Example: c(kommissionen)=7108, c(commission)=9355, c(kommissionen, commission)=6938
             Dice = 2 * 6938 / (7108 + 9355) = 0.84
"""
import csv
from collections import Counter, defaultdict

import sys
from pathlib import Path

# Makes the file runnable both with `uv run ...` and directly with
# `python path/to/file.py` (for example on Windows without uv): the src folder is
# added to Python's search path so `translation_model` can always be imported.
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from translation_model.corpus import read_pairs

# Project folder (two levels above this file), so the paths work from any terminal folder
PROJECT_DIR = SRC_DIR.parent
SV_FILE = PROJECT_DIR / "sv-en" / "europarl-v7.sv-en.sv"
EN_FILE = PROJECT_DIR / "sv-en" / "europarl-v7.sv-en.en"
N_PAIRS = 250_000  # number of sentence pairs to read
CSV_FILE = PROJECT_DIR / "translations.csv"  # where export_csv() writes the top translations
CSV_TOTAL_FILE = PROJECT_DIR / "translations_total.csv"  # where export_csv() writes all translations


class Cooccurrence:
    def __init__(self, pairs):
        """Goes through all sentence pairs once and stores what is needed for counting."""
        self.en_sentences = []  # list of sets of English words in each sentence (index corresponds to sentence index)
        self.sv_index = defaultdict(list)  # key is the swedish word s, value is a list of sentence indices where s appears
        self.c_en = Counter()  # c(e) = number of sentences containing the English word e (integer)

        for i, (sv, en) in enumerate(pairs):
            """Initialize the counters for each sentence pair.
            i is the index of the sentence pair, sv is the Swedish sentence, en is the English sentence."""
            en_words = set(en) # all the English words in the sentence (set to avoid duplicates)
            self.en_sentences.append(en_words) # stores the set of English words for this sentence index
            self.c_en.update(en_words)  # counts the occurrences of each English word across all sentences
            for s in set(sv): # for each unique Swedish word in current sentence
                self.sv_index[s].append(i) # store the index of the sentence where the Swedish word appears

    def c_sv(self, s):
        """c(s) = number of sentences containing s."""
        return len(self.sv_index.get(s, [])) # self.sv_index.get(s, []) returns the list of sentence indices where s appears, len() gives the count

    def translate(self, s, top=5):
        """The `top` English words with the highest Dice score for s: [(e, c(s,e), dice), ...]"""
        # c(s,e): count English words in the sentences where s appears.
        c_se = Counter()
        for i in self.sv_index.get(s, []): # for each sentence index where the Swedish word s appears
            c_se.update(self.en_sentences[i]) # update the counter for each English word in that sentence

        c_s = self.c_sv(s) # number of sentences containing the Swedish word s
        results = []
        for e, k in c_se.items(): # for each English word e and its count k in the sentences where s appears
            #Dice(s, e) = 2 * c(s,e) / (c(s) + c(e))
            results.append((e, k, 2 * k / (c_s + self.c_en[e])))
        results.sort(key=lambda r: r[2], reverse=True) # sort the results by Dice score in descending order
        return results[:top]

    def export_csv(self, path, n_best=100, top=1, min_count=1000):
        """Writes the `n_best` Swedish-English pairs with the highest Dice score to a CSV file.

        For each Swedish word we take its `top` best translations, put all of these
        pairs in one list, sort the list by Dice score and keep only the `n_best` first.

        Only Swedish words that appear in at least `min_count` sentences are included.
        Rarer words have unreliable Dice scores: if c(s) = 1, every English word in
        that single sentence looks like an equally good translation.

        Returns the number of pairs written.
        """
        # Collect the Swedish words that are frequent enough
        words = []
        words_total = []
        for s in self.sv_index:
            if self.c_sv(s) >= min_count:
                words.append(s)
            words_total.append(s)
            

        # Collect all candidate pairs as rows: (s, c(s), e, c(s,e), c(e), dice)
        # A list (not a dict keyed by dice) so pairs with the same score don't overwrite each other.
        rows = []
        rows_total = []
        for s in words:
            c_s = self.c_sv(s)
            translations = self.translate(s, top=top)

            for e, k, dice in translations:
                c_e = self.c_en[e]
                rows.append((s, c_s, e, k, c_e, dice))

        for s in words_total:
                    c_s = self.c_sv(s)
                    translations = self.translate(s, top=top)
        
                    for e, k, dice in translations:
                        c_e = self.c_en[e]
                        rows_total.append((s, c_s, e, k, c_e, dice))

        # Highest Dice score first, then keep only the best pairs
        rows.sort(key=lambda row: row[5], reverse=True)
        best_rows = rows[:n_best]

        with open(path, "w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["swedish", "c_s", "english", "c_se", "c_e", "dice"])

            for s, c_s, e, k, c_e, dice in best_rows:
                writer.writerow([s, c_s, e, k, c_e, f"{dice:.4f}"])

        with open(CSV_TOTAL_FILE, "w", encoding="utf8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["swedish", "c_s", "english", "c_se", "c_e", "dice"])
        
                    for s, c_s, e, k, c_e, dice in rows_total:
                        writer.writerow([s, c_s, e, k, c_e, f"{dice:.4f}"])

        return len(best_rows)


def main():
    print(f"Läser {N_PAIRS} meningspar ...")
    pairs = read_pairs(SV_FILE, EN_FILE, N_PAIRS)
    model = Cooccurrence(pairs)
    model.export_csv(CSV_FILE)
    print("Klart. Skriv ett svenskt ord (tom rad avslutar).")

    while True:
        s = input("> ").strip().lower()
        if not s:
            break
        print(f"  c({s}) = {model.c_sv(s)}")
        for e, k, dice in model.translate(s):
            print(f"  {e:15} c(s,e)={k:<6} c(e)={model.c_en[e]:<6} dice={dice:.3f}")


if __name__ == "__main__":
    main()
