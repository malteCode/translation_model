"""Bootstrapped bilingual Random Indexing.

Starting point: the seed dictionary in translations.csv (the Swedish-English pairs
with the highest Dice score, written by cooccurrence.py).

The idea:
    1. Each pair in the dictionary gets ONE random index vector, shared by the
       Swedish and the English word. All other words have no index vector (= zero vector).
    2. We count, once per language, which words appear close to each word (the context).
    3. The context vector of a word is the sum of the index vectors of its context words,
       weighted by how often they appear. Only dictionary words contribute, and since a
       pair shares its index vector, Swedish and English context vectors can be compared.
    4. For each Swedish word we find the English word with the most similar context
       vector (cosine similarity, nearest neighbour). The best of these pairs are
       added to the dictionary and get a new shared index vector.
    5. Repeat from step 3 until no new pairs are found.
"""
import csv
import random
from collections import Counter, defaultdict

import numpy as np

import sys
from pathlib import Path

# Makes the file runnable both with `uv run ...` and directly with
# `python path/to/file.py` (for example on Windows without uv): the src folder is
# added to Python's search path so `translation_model` can always be imported.
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from translation_model.cooccurrence import CSV_FILE, EN_FILE, PROJECT_DIR, SV_FILE
from translation_model.corpus import read_pairs

N_PAIRS = 250000 # the number of sentence pairs to read from the Europarl corpus
DIMENSION = 2000  # length of the index and context vectors
NON_ZERO = 100  # number of non-zero positions (+1 or -1) in each index vector
WINDOW = 2  # number of words to the left and to the right counted as context
MIN_COUNT = 100  # a word must appear at least this many times to be a candidate
N_NEW = 10  # maximum number of new pairs added per iteration
MAX_ITERATIONS = 10  # stop after this many iterations even if new pairs are still found
DICTIONARY_FILE = PROJECT_DIR / "dictionary.csv"  # where the final dictionary is written


class BilingualRandomIndexing:
    def __init__(self, pairs):
        """Counts contexts and word frequencies for both languages (done only once)."""
        # Split the sentence pairs into one list of Swedish and one list of English sentences
        sv_sentences = []
        en_sentences = []
        for sv, en in pairs:
            sv_sentences.append(sv)
            en_sentences.append(en)

        # Context counts: word -> Counter(context word -> number of times seen nearby)
        self.sv_contexts = self.count_contexts(sv_sentences)
        self.en_contexts = self.count_contexts(en_sentences)

        # Word frequencies: word -> number of times the word appears in the corpus
        self.sv_freq = self.count_words(sv_sentences)
        self.en_freq = self.count_words(en_sentences)

        # Index vectors of the dictionary words: word -> list of (position, sign).
        # Words that are not in the dictionary have no entry (their index vector is zero).
        self.sv_index_vectors = {}
        self.en_index_vectors = {}

        # The dictionary itself: list of (swedish, english, iteration, score)
        self.dictionary = []

    def count_contexts(self, sentences):
        """For each word, counts the words within WINDOW positions to the left and right.

        'den gemensamma fiskepolitiken' with WINDOW = 2 gives for example
        contexts['gemensamma'] = Counter({'den': 1, 'fiskepolitiken': 1})
        """
        contexts = defaultdict(Counter)
        for sentence in sentences:
            for i in range(len(sentence)):
                word = sentence[i]

                # Words to the left of position i (stop at the start of the sentence)
                left_start =  0 #max(0, i - WINDOW)
                for j in range(left_start, i):
                    contexts[word][sentence[j]] += 1

                # Words to the right of position i (stop at the end of the sentence)
                right_end = len(sentence) #min(len(sentence), i + WINDOW + 1)
                for j in range(i + 1, right_end):
                    contexts[word][sentence[j]] += 1

        return contexts

    def count_words(self, sentences):
        """Counts how many times each word appears in total."""
        freq = Counter()
        for sentence in sentences:
            freq.update(sentence)
        return freq

    def new_index_vector(self):
        """A sparse random index vector: NON_ZERO distinct positions, each with +1 or -1.

        Stored as a list of (position, sign) instead of a full numpy array,
        since almost all of its DIMENSION values are zero.
        """
        # random.sample picks distinct positions, so no position is used twice
        positions = random.sample(range(DIMENSION), NON_ZERO)

        index_vector = []
        for position in positions:
            sign = random.choice([-1, 1])
            index_vector.append((position, sign))
        return index_vector

    def add_pair(self, s, e, iteration, score):
        """Adds the pair (s, e) to the dictionary, sharing one new index vector."""
        index_vector = self.new_index_vector()
        self.sv_index_vectors[s] = index_vector
        self.en_index_vectors[e] = index_vector
        self.dictionary.append((s, e, iteration, score))

    def load_seeds(self, path):
        """Reads the seed pairs from the CSV written by cooccurrence.py (iteration 0)."""
        with open(path, encoding="utf8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                s = row["swedish"]
                e = row["english"]
                dice = float(row["dice"])
                self.add_pair(s, e, 0, dice)

    def context_vector(self, word, contexts, index_vectors):
        """Sum of the index vectors of the context words, weighted by their counts.

        Context words without an index vector (not in the dictionary) add nothing.
        """
        vector = np.zeros(DIMENSION)
        for context_word, count in contexts[word].items():
            if context_word not in index_vectors:
                continue

            for position, sign in index_vectors[context_word]:
                vector[position] += count * sign
        return vector

    def context_matrix(self, words, contexts, index_vectors):
        """One context vector per word as rows of a matrix, each normalized to length 1.

        After normalizing, the dot product of two rows is their cosine similarity.
        A row that is all zeros stays zero (avoids dividing by zero).
        """
        matrix = np.zeros((len(words), DIMENSION))
        for row, word in enumerate(words):
            vector = self.context_vector(word, contexts, index_vectors)

            length = np.linalg.norm(vector)
            if length > 0:
                vector = vector / length

            matrix[row] = vector
        return matrix

    def candidates(self, freq, index_vectors):
        """Words that are frequent enough and not yet in the dictionary."""
        words = []
        for word, count in freq.items():
            if count < MIN_COUNT:
                continue
            if word in index_vectors:
                continue
            words.append(word)
        return words

    def find_new_pairs(self):
        """Finds the best new (swedish, english, similarity) pairs, at most N_NEW of them.

        For each Swedish candidate, its nearest English neighbour by cosine similarity
        is a possible pair. The pairs are sorted by similarity and the best are kept,
        using each English word at most once.
        """
        sv_words = self.candidates(self.sv_freq, self.sv_index_vectors)
        en_words = self.candidates(self.en_freq, self.en_index_vectors)
        if len(sv_words) == 0 or len(en_words) == 0:
            return []

        sv_matrix = self.context_matrix(sv_words, self.sv_contexts, self.sv_index_vectors)
        en_matrix = self.context_matrix(en_words, self.en_contexts, self.en_index_vectors)

        # similarities[i, j] = cosine similarity between sv_words[i] and en_words[j]
        similarities = sv_matrix @ en_matrix.T

        # Nearest English neighbour for each Swedish word
        proposals = []
        for i in range(len(sv_words)):
            j = int(np.argmax(similarities[i]))
            similarity = float(similarities[i, j])
            proposals.append((sv_words[i], en_words[j], similarity))

        # Most similar pairs first
        proposals.sort(key=lambda proposal: proposal[2], reverse=True)

        # Keep the best pairs, skipping English words that are already used
        new_pairs = []
        used_en_words = set()
        for s, e, similarity in proposals:
            if len(new_pairs) == N_NEW:
                break
            if similarity <= 0.5:  # ignore weak similarities
                break
            if e in used_en_words:
                continue

            new_pairs.append((s, e, similarity))
            used_en_words.add(e)

        return new_pairs

    def run(self):
        """Grows the dictionary until no new pairs are found or MAX_ITERATIONS is reached."""
        for iteration in range(1, MAX_ITERATIONS + 1):
            new_pairs = self.find_new_pairs()
            if len(new_pairs) == 0:
                break

            for s, e, similarity in new_pairs:
                self.add_pair(s, e, iteration, similarity)

    def write_dictionary(self, path):
        """Writes the dictionary to a CSV file, in the order the pairs were found."""
        with open(path, "w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["swedish", "english", "iteration", "score"])

            for s, e, iteration, score in self.dictionary:
                writer.writerow([s, e, iteration, f"{score:.4f}"])


def main():
    pairs = read_pairs(SV_FILE, EN_FILE, N_PAIRS)
    model = BilingualRandomIndexing(pairs)
    model.load_seeds(CSV_FILE)
    model.run()
    model.write_dictionary(DICTIONARY_FILE)


if __name__ == "__main__":
    main()
