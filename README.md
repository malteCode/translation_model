# translation-model

A small program that learns Swedish → English word translations on its own,
just by reading lots of sentences that already exist in both languages.

## The idea

We use the **Europarl corpus** (`sv-en/`): speeches from the European Parliament,
where every Swedish sentence sits next to its English translation.

If a Swedish word and an English word keep showing up in the *same* sentence pair,
they probably mean the same thing. For example, almost every time *kommissionen*
appears in a Swedish sentence, *commission* appears in the English one.

For each word pair we count:

- how many sentence pairs contain the Swedish word,
- how many contain the English word,
- how many contain **both**.

These counts are combined into a **Dice score** between 0 and 1:

```
Dice = 2 × (both) / (Swedish + English)
```

1.0 means the words always appear together, 0.0 means they never do.
The English words with the highest score are the suggested translations.

The results from the cooccurrence is then used as the foundation for therandom indexing and context model
With the results we find a few starting words (wiht the highest dice score)
These word pairs will start the seeddictionary
We are sure of the pairs and give them the same ranodm vector
All other words are generated a ranodom vecotr (swedish and english words)
We have two seperate models (one for the swedish corpus and one for the english)
We iterate through one time collecting all context words. When we have done this we calculate all context vecotrs
Then we find the swedish-english words with the highest context similiarities and these will be added to the dictionary
and receive the same random index vecor. 
ALl context is then calculated again with these new index vecotrs and further pairs are found

## Random Indexing

With the results from the cooccurrence:
1.0 means the words always appear together, 0.0 means they never do.
Select the 50 swedish-english pars with the single highest dice-socre
These pairs create the seed-dictionary as a starting point
Random Index vectors for these are given identically for the pair
The rest of the words are given zero-vector as their index-vector

In the first iteration a context-matrix is created:
"den gemensamma fiske politiken ..."
"inom fiske och jordbruk ..."
M_sv[fiske] = {gemensamma: 312, politiken: 280, inom: 95, och: 410, ...}
M_en[fishing] = {common: 298, policy: 301, in: 120, and: 390, ...}

With these 50 starting index vectors we calcultate the context vecots for the rest
After the first iteration we take under some creterion the best pairs
These pars random index vectors are changed from zero to a non-zero element vectors

Using the context-matrix we can update the context vecotrs and iterate 

Stor once no new paris are found

## Running it

The program reads the first 100,000 sentence pairs (change `N_PAIRS` in
`cooccurrence.py` to use more or fewer). Then type a Swedish word and press
Enter to see its 5 best English translations. An empty line quits.

Example output for `kommissionen`:

```
  commission      c(s,e)=6938   c(e)=9355   dice=0.840
```

- `c(s,e)` – sentence pairs containing both words
- `c(e)` – sentence pairs containing the English word
- `dice` – the score (higher = more likely translation)

## Exporting all translations to a CSV file

When the program starts, it also writes `translations.csv`: the 3 best English
translations for every Swedish word, one row per word and rank. Columns:

- `swedish` – the Swedish word
- `c_s` – sentence pairs containing the Swedish word
- `rank` – 1 is the best translation, 3 the third best
- `english`, `c_se`, `c_e`, `dice` – same meaning as in the output above

Words that appear in fewer than 5 sentence pairs are skipped. With so few examples
the Dice score is mostly guesswork: a word seen only once scores equally well with
every English word in that one sentence. About half of all Swedish words are this rare.

## Files

- `src/translation_model/corpus.py` – reads the sentence pairs and splits them into words
- `src/translation_model/cooccurrence.py` – counts co-occurrences and scores them with Dice
