# Tokenization (Theory & Algorithms)

## 1. What Is Tokenization? (The Boundary Layer)

Large Language Models cannot read characters or strings — inside a Transformer, every operation is matrix multiplication over numbers. Before text enters the model, a **tokenizer** translates strings into integer IDs, and at the end translates predicted integer IDs back into text:

- `encode(str) -> list[int]`
- `decode(list[int]) -> str`

Inside the model, the very first layer is an embedding lookup table of shape `(vocab_size, d_model)` (`nn.Embedding(vocab_size, d_model)`), and the final `lm_head` outputs logits over those same `vocab_size` integers. Tokenization lives completely outside the neural network as a lossless translation layer.

### Word-Level vs. Character-Level vs. Subword

Consider the sentence: `"Don't you love Transformers?"` or `"I love playing football"`:

| Granularity | How It Splits | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Word-level** | Splits on spaces/punctuation (`["Do", "n't", "you", "love", "Transformers", "?"]`) | Short sequences; each token carries full meaning | Vocabulary explodes (`"love"`, `"loving"`, `"loved"`, `"lovingly"`, typos, code, numbers); unseen words collapse into `<unk>` (Unknown) |
| **Character-level** | One ID per character (`["D", "o", "n", "'", "t", ...]`) | Tiny vocabulary; no `<unk>` | Sequences become huge (attention cost grows quadratically `O(L^2)`); single letters carry weak meaning |
| **Subword** | Common words stay intact (`" love"`); rare/long words split into pieces (`"playing"` → `"play"` + `"ing"`, `"annoyingly"` → `["annoying", "ly"]`) | Compact vocabulary + short sequences + handles unseen words | Introduces boundary quirks (spelling, arithmetic, trailing spaces) |

> **Why Subwords Shine in Languages Like Turkish:** Agglutinative languages build long words by stacking suffixes onto roots (root + plural + possessive + case). Subword tokenization learns the root and reusable suffixes once instead of memorizing millions of full-word combinations.

### The Vocabulary Size (`vocab_size`) Tradeoff
- **Larger vocabulary** (e.g., GPT-2 `50,257` → GPT-4 `100,277` → GPT-4o `200,019`): better compression, shorter token sequences, more text fits in context, faster generation.
- **Cost of a larger vocabulary:** larger embedding and `lm_head` matrices (`vocab_size × d_model`), and rare tokens get seen less often during training (under-trained embeddings).

---

## 2. Text Representation: Unicode Code Points vs. UTF-8 Bytes

Before building subwords, we need a base alphabet.

### Unicode Code Points (`ord()` / `chr()`)
In Python, strings are sequences of Unicode code points:
- `'a'` → `97` (`U+0061`)
- `'A'` → `65` (`U+0041`)
- `'न'` (Hindi) → `2344` (`U+0928`)
- `'👋'` (Emoji) → `128075` (`U+1F44B`)

There are over **150,000** assigned Unicode characters across world scripts and emojis. Using raw Unicode code points as the base vocabulary would be massive and sparse.

### Why UTF-8 Bytes (`0..255`) Win
Instead, we convert strings to bytes via `text.encode("utf-8")`. Every byte is an integer from **`0` to `255`**, giving a clean base vocabulary of **256 tokens**:
- `'a'` → `[97]` (1 byte)
- `'hi'` → `[104, 105]` (2 bytes)
- `'न'` → `[224, 164, 168]` (3 bytes)
- `'👋'` → `[240, 159, 145, 139]` (4 bytes)

**Why UTF-8 instead of UTF-16 or UTF-32?**
- **UTF-32:** Fixed 4 bytes per character — `"hi"` takes **8 bytes** (`[0,0,0,104, 0,0,0,105]`), wasting 75% on zeros for ASCII.
- **UTF-16:** 2 or 4 bytes per character — `"hi"` takes **4 bytes**, still half wasted zeros.
- **UTF-8:** Variable-length (1 byte for ASCII, 2–4 bytes for non-ASCII). Compact for English/code while still representing *every* symbol on Earth in `0..255`.

### Decoding Safety (`errors="replace"`)
If a model predicts an incomplete or invalid byte sequence (for example, only the first two bytes `[240, 159]` of a 4-byte emoji), `bytes([240, 159]).decode("utf-8")` raises `UnicodeDecodeError`. Production tokenizers always pass `errors="replace"`, turning invalid byte sequences into the Unicode replacement character `` (`U+FFFD`).

---

## 3. Tokenization Algorithms (Word, Character & Subword)

### 3.1 Word-Level Tokenization
**Core Idea:** Unlike modern subword tokenizers (which rely on statistical training), word-based tokenizers mostly use rule-based, dictionary-based, or delimiter-splitting algorithms so that every unique word gets an integer ID.

#### How It Works (Small Example)
Suppose we tokenize:
```text
"Don't you love Transformers? We sure do."
```
1. **Split into word tokens:**
   ```text
   ["Do", "n't", "you", "love", "Transformers", "?", "We", "sure", "do", "."]
   ```
2. **Build a vocabulary dictionary** (plus a fallback `<unk>` token):
   ```text
   {"<unk>": 0, "Do": 1, "n't": 2, "you": 3, "love": 4, "Transformers": 5, "?": 6, ...}
   ```
3. **Encode a new sentence** `"You love Transformerize!"`:
   - `"You"` (capitalized!) and `"Transformerize"` aren't exact matches in the vocab, so it degrades to:
     `["<unk>", "love", "<unk>", "<unk>"]` → `[0, 4, 0, 0]`

#### Common Word-Based Tokenization Algorithms
- **Whitespace & Delimiter Splitting:** The simplest approach — splitting wherever spaces or punctuation appear (e.g., Python's `.split()`).
- **Rule-Based & Regex Tokenizers:** Uses handcrafted regex and language rules for contractions (`"don't"` → `["do", "n't"]`), hyphens, and punctuation. Well-known examples include the **Penn Treebank** algorithm (NLTK's `TreebankWordTokenizer`) and **spaCy**'s rule-based tokenizer.
- **Dictionary & Statistical Segmentation (for spaceless languages like Chinese, Japanese, Thai):**
  - **MaxMatch (Maximum Matching):** Greedy algorithm that scans text and matches the longest possible word present in a predefined dictionary (e.g., matching `"wecanscantext"` against `{"we", "can", "scan", "text"}` → `["we", "can", "scan", "text"]`).
  - **HMM / Viterbi & CRF:** Probabilistic models (used in **Jieba** and **MeCab**) that find the most likely word boundaries using context and character transition probabilities.
- **Word N-gram Tokenization:** Groups consecutive words into fixed-size sliding windows rather than single words (e.g., bigrams for `"I love AI"` → `["I love", "love AI"]`).

#### Pros & Cons
- **Pros:**
  - Produces short sequences (10 tokens for a whole sentence).
  - Each token carries strong, complete semantic meaning (`"love"`).
- **Cons:**
  - **Vocabulary explosion:** Every inflection (`"love"`, `"loving"`, `"loved"`, `"lovingly"`), capitalization (`"love"`, `"Love"`, `"LOVE"`), typo (`"loooove"`), number, and code identifier needs a separate ID. Real corpora easily hit hundreds of thousands or millions of unique words.
  - **Massive model overhead:** Even a 500k vocabulary with `d_model = 4096` requires over **2 billion parameters** just for the embedding table (and another 2 billion for `lm_head`).
  - **Information loss via `<unk>`:** Any unseen word collapses into the same `<unk>` ID, so the model cannot even tell what the unknown word looked like.
  - **Language-specific complexity:** Fails on spaceless languages without extra segmentation models.

---

### 3.2 Character-Level Tokenization
**Core Idea:** Because character boundaries already exist in text, character-based tokenization focuses on how characters are represented rather than boundary-detection rules.

#### How It Works (Small Example)
Using `"Don't you love"`:
1. **Split into character tokens:**
   ```text
   ["D", "o", "n", "'", "t", " ", "y", "o", "u", " ", "l", "o", "v", "e"]
   ```
2. **Vocabulary:** Just the unique letters, digits, spaces, and punctuation seen in training (typically ~100–256 tokens for English).
3. **Encode a typo or unseen word** like `"Transformerize"`:
   Every letter is known, so nothing is lost into `<unk>` (as long as the script was seen during training).

#### Common Character-Based Tokenization Algorithms
- **Direct Character Splitting:** Splits a string into individual Unicode code points (`"hello"` → `["h", "e", "l", "l", "o"]`).
- **Byte-Level Tokenization:** Converts text into raw UTF-8 bytes rather than characters, capping the vocabulary at exactly **256** possible byte values (used in "tokenizer-free" models like **ByT5**).
- **Unicode Grapheme Cluster Segmentation (UAX #29):** Follows the Unicode Standard algorithm to keep multi-codepoint visual characters together as one token instead of splitting them apart (e.g., keeping `"👋🏽"` or `"e\u0301"` `"é"` as a single token rather than 2 separate code points).
- **Character N-grams:** Breaks words into overlapping chunks of $n$ characters (e.g., `"apple"` with $n=3$ → `["app", "ppl", "ple"]`). Models like **FastText** use this to stay resilient to typos and rare words.

#### Pros & Cons
- **Pros:**
  - **Tiny vocabulary:** Minimal memory for `nn.Embedding` and `lm_head`.
  - **Handles unseen words and spelling natively:** Typos, rare names, and morphological variants (`"love"` vs `"loving"`) are decomposed cleanly without `<unk>` for known scripts.
- **Cons:**
  - **Very long sequences:** An average English word is ~5 characters (plus space), making sequences **5x–6x longer** than word/subword tokens. Because Transformer self-attention scales quadratically (`O(L^2)`), 5x longer sequences mean ~25x more attention work and much less text fitting inside the context window.
  - **Weak per-token semantics:** A single `'l'` carries almost no meaning compared to `"love"`, forcing the model to burn early layers just reassembling letters into recognizable words.
  - **Still hits `<unk>` on rare Unicode:** Unless paired with raw UTF-8 bytes (`0..255`), an unseen emoji or foreign character still maps to `<unk>`.

---

### 3.3 Why Subword Tokenization Bridges Both
Subword algorithms sit directly between word-level and character-level:
- **Frequent words** stay intact as 1 token (`"hug"`, `" love"`).
- **Rare or compound words** split into reusable meaningful pieces (`"annoyingly"` → `["annoying", "ly"]` or `["annoy", "ing", "ly"]`).
- **Unknown strings** decompose all the way down to base characters (or UTF-8 bytes `0..255` in byte-level tokenizers), eliminating `<unk>`.

To compare all subword algorithms fairly, trace them on the same mini-corpus, where each tuple is `(word, frequency)`:

```text
("hug", 10), ("pug", 5), ("pun", 12), ("bun", 4), ("hugs", 5)
```

---

### 3.4 Byte Pair Encoding (BPE)
**Used by:** GPT-2, GPT-4, GPT-4o, Llama 3, Qwen2, DeepSeek

**Core Idea:** Bottom-up greedy compression — repeatedly find the **most frequent adjacent pair** of tokens and merge it into a single new token ID.

#### A. Walkthrough on `hug / pug / pun / bun / hugs`
1. **Base vocabulary:** `["b", "g", "h", "n", "p", "s", "u"]`
   ```text
   ("h" "u" "g", 10), ("p" "u" "g", 5), ("p" "u" "n", 12), ("b" "u" "n", 4), ("h" "u" "g" "s", 5)
   ```
2. **Count adjacent pairs:**
   - `"u" + "g"` = `10 + 5 + 5 = 20` *(Winner)*
   - `"p" + "u"` = `5 + 12 = 17`
   - `"u" + "n"` = `12 + 4 = 16`
   - `"h" + "u"` = `10 + 5 = 15`
   - `"g" + "s"` = `5`
   - `"b" + "u"` = `4`
3. **Merge 1 (`"ug"`):**
   ```text
   ("h" "ug", 10), ("p" "ug", 5), ("p" "u" "n", 12), ("b" "u" "n", 4), ("h" "ug" "s", 5)
   ```
4. **Merge 2 (`"un"`):** Now `"p"+"u"` dropped to `12` (since `"pug"` became `"p" "ug"`), so `"u"+"n"` (`12 + 4 = 16`) wins and merges into `"un"`.
   ```text
   ("h" "ug", 10), ("p" "ug", 5), ("p" "un", 12), ("b" "un", 4), ("h" "ug" "s", 5)
   ```
5. Repeat until `len(vocab) == target_vocab_size` (`base_vocab + num_merges`).

#### B. Byte-Level BPE (Raw UTF-8 Trace: `"aaabdaaabac"`)
Instead of characters, **Byte-Level BPE** uses the **256 raw UTF-8 bytes (`0..255`)** as the base vocabulary so `<unk>` never occurs (e.g., GPT-2 has `256 bytes + 50,000 merges + 1 <|endoftext|> = 50,257`).

Tracing `"aaabdaaabac"` (`a=97, b=98, c=99, d=100`):
- **Step 0 (11 tokens):** `[97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]` (`a a a b d a a a b a c`)
- **Step 1:** Most frequent pair `(97, 97)` (count 4) → mint `256` (`"aa"`). Scanning left-to-right (non-overlapping), `aaa` becomes `[256, 97]`:
  `[256, 97, 98, 100, 256, 97, 98, 97, 99]` (9 tokens)
- **Step 2:** `(256, 97)` (count 2) → mint `257` (`"aaa"`):
  `[257, 98, 100, 257, 98, 97, 99]` (7 tokens)
- **Step 3:** `(257, 98)` (count 2) → mint `258` (`"aaab"`):
  `[258, 100, 258, 97, 99]` (5 tokens — `2.2x` compression)

#### C. Decoding & The Crucial Encoding Rule
- **Decoding (`decode(ids)`):** Initialize `vocab = {i: bytes([i]) for i in range(256)}`, then replay merges **in exact creation order** from `256` upward: `vocab[new_id] = vocab[p0] + vocab[p1]`. Look up every ID, concatenate bytes, and decode UTF-8 (`errors="replace"`).
- **Encoding (`encode(text)` — The #1 Trap):** You must **not** apply merges in random order or by frequency inside the test string. Instead, find all adjacent pairs in the current sequence and **always merge the pair with the lowest merge rank (smallest/earliest learned `new_id`)** first!
  - *Example:* Given rules `256=(a,a)`, `257=(256,a)`, `258=(257,b)`, `259=(b,a)`, encoding `"aaaba"` (`[a, a, a, b, a]`):
    - Merging `(b, a) -> 259` early would leave `[a, a, a, 259] → [257, 259]`, blocking `258`.
    - Merging lowest rank first (`256 → 257 → 258`) gives `[258, 97]` (`"aaab"` + `"a"`), matching training order!

---

### 3.5 WordPiece
**Used by:** BERT, DistilBERT, Electra

**Core Idea:** Bottom-up merging like BPE, **except** instead of picking the most frequent pair, it picks the pair with the **strongest mutual association** (appears together more often than chance predicts):

$$\text{score}(A, B) = \frac{\text{frequency}(AB)}{\text{frequency}(A) \times \text{frequency}(B)}$$

#### Walkthrough on `hug / pug / pun / bun / hugs`
Individual letter counts: `u=36`, `g=20`, `p=17`, `n=16`, `h=15`, `s=5`, `b=4`.

| Pair | Pair Freq | WordPiece Score |
| :--- | :--- | :--- |
| `"u" + "g"` | 20 | `20 / (36 × 20) = 0.028` |
| `"u" + "n"` | 16 | `16 / (36 × 16) = 0.028` |
| `"h" + "u"` | 15 | `15 / (15 × 36) = 0.028` |
| **`"g" + "s"`** | **5** | **`5 / (20 × 5) = 0.050` (Winner)** |

- **Why `"g" + "s"` wins:** `"u"` appears everywhere (`36` times), so seeing `"u"` next to `"g"` is unremarkable. By contrast, `100%` of `"s"` occurrences follow `"g"` — they have a tight mutual bond.
- **Inference & `##` prefix:** Real WordPiece (BERT) prefixes non-initial subwords with `##` (e.g., `["play", "##ing"]`) and encodes new text via **greedy longest-match-first** scanning rather than replaying merge ranks. Unseen characters map to `[UNK]`.

---

### 3.6 Unigram LM
**Used by:** T5, BigBird, Pegasus, ALBERT

**Core Idea:** **Top-down pruning** (opposite of BPE). Start with a huge candidate vocabulary of substrings and iteratively delete the least valuable pieces.

#### Walkthrough on `hug / pug / pun / bun / hugs`
1. **Start big:** Build a large candidate vocabulary (`["b", "g", "h", "n", "p", "s", "u", "hu", "ug", "un", "pu", "bu", "gs", "hug", "pug", "pun", "bun", "ugs", "hugs"]`) and assign each token a probability.
2. **Score corpus splits:** Compute how well the vocabulary tokenizes the training data (minimizing negative log-likelihood loss across all words).
3. **Measure removal impact:**
   - Deleting **`"pu"`** barely increases loss (`"pug"` falls back to `["p", "ug"]`, `"pun"` to `["p", "un"]`).
   - Deleting **`"ug"`** causes a large loss spike because `"hug"`, `"pug"`, and `"hugs"` (20 words total) all rely on it.
4. **Prune & repeat:** Drop the bottom **10%–20%** of tokens that raise loss the least (always keeping single base characters so every word remains tokenizable), then recompute probabilities until reaching `target_vocab_size`.
5. **Inference superpower:** A word like `"hugs"` can split multiple ways (`["hug", "s"]`, `["h", "ug", "s"]`, `["h", "u", "g", "s"]`). Unigram picks the **highest-probability** segmentation at inference (via Viterbi), and can even **randomly sample** segmentations during training (*subword regularization*).

---

### 3.7 SentencePiece
**Used by:** Llama 1 & 2, Mistral, Gemma, T5

**Core Idea:** Not a separate merge formula — it is a **tokenization framework** that runs **either BPE or Unigram** directly on the raw text stream without language-specific pre-tokenization.

- **Why it exists:** Standard BPE/Unigram assume spaces separate words, which fails for languages without spaces (Chinese, Japanese, Thai) and loses exact whitespace info.
- **How it works:** Treats whitespace as a visible meta-character **`▁`** (`U+2581`):
  ```text
  ("▁hug", 10), ("▁pug", 5), ("▁pun", 12), ("▁bun", 4), ("▁hugs", 5)
  ```
- **Decoding:** Concatenate tokens and replace `"▁"` with `" "` — completely lossless.
- **Byte fallback:** Modern SentencePiece configs enable `byte_fallback=True` (mapping unknown code points to `<0xXX>` byte tokens), eliminating `<unk>`.

---

### 3.8 Algorithm Comparison Summary

| Algorithm | Direction | How It Decides | How It Tokenizes New Text | Spaces & Unknowns |
| :--- | :--- | :--- | :--- | :--- |
| **Word-level** | Fixed list | Whole words from corpus | Exact word lookup | Splits on space; needs `<unk>` |
| **Character-level** | Fixed list | Individual characters | 1 token per character | Tiny vocab; huge sequences |
| **BPE** | Bottom-up (merge) | Most **frequent** pair | Replay merges in **learned rank order** | Byte-level (256 bytes) = zero `<unk>` |
| **WordPiece** | Bottom-up (merge) | Highest mutual score `freq(AB)/(freq(A)*freq(B))` | **Longest-match-first** greedy scan (`##`) | Uses `[UNK]` on unseen base chars |
| **Unigram** | Top-down (prune) | Keep pieces minimizing **corpus loss** | **Highest-probability** split (or sampling) | Usually paired with SentencePiece |
| **SentencePiece** | Wrapper (BPE or Unigram) | Runs BPE or Unigram on raw stream | Uses `"▁"` for spaces | Great for Chinese/Japanese; `byte_fallback` removes `<unk>` |

---

## 4. Production GPT Tokenizers: Regex Pre-Tokenization & `bytes_to_unicode()`

Running pure BPE on raw text lets words merge with adjacent punctuation (`"dog."`, `"dog!"`, `"dog?"`, `"dog,"`), creating duplicate vocabulary entries for the same root word.

### Regex Pre-Tokenization
GPT-2 and GPT-4 split text into chunks using a regex **before** BPE, forbidding merges from crossing chunk boundaries. Because Python's built-in `re` does not support Unicode property classes (`\p{L}` for letters, `\p{N}` for numbers) or possessive quantifiers (`++`), GPT tokenizers use the third-party `regex` library.

**GPT-2 (`r50k_base`) pattern:**
```python
r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```
- Leading space attaches to words (` ?\p{L}+` → `" world"` is one chunk).
- `\s+(?!\S)` isolates multi-space runs while leaving the single space right before a word attached to that word.

**GPT-4 (`cl100k_base`) improvements (e.g., on `"Hello's DON'T 1234567!"`):**
1. **Case-insensitive contractions (`(?i:[sdmt]|ll|ve|re)`):** `'T` in `"DON'T"` stays intact (`[" DON", "'T"]`) instead of splitting `["'", "T"]` as GPT-2 did.
2. **1–3 digit chunking (`\p{N}{1,3}`):** Numbers split cleanly into at most 3 digits (`"1234567"` → `"123"`, `"456"`, `"7"`).
3. **Code indentation & newline handling:** Consecutive spaces (`"    "`) can merge into single tokens and `\r`/`\n` are explicitly separated (`\s*[\r\n]+`), dramatically improving code token efficiency.
4. **GPT-4o (`o200k_base`):** Expands vocabulary to ~200k tokens with a multi-branch Unicode pattern that compresses non-English scripts and code much better.

### Why GPT-2 Vocab Files Show `Ġ` and `Ċ` (`bytes_to_unicode()`)
To save `vocab.json` and `merges.txt` safely as line-delimited text files in 2019 without spaces or newlines breaking parsing, GPT-2 shifted the 68 control/whitespace bytes (`0..32`, `127..160`, `173`) to printable Unicode characters starting at `256`:
- Space (`32`) → `chr(256 + 32) = 'Ġ'` (`" hello"` prints as `"Ġhello"`)
- Newline (`10`) → `chr(256 + 10) = 'Ċ'`

*(Note: When reconstructing OpenAI's real `cl100k_base` weights from `tiktoken`, raw byte IDs `0..255` are also permuted via a `byte_shuffle` table rather than being strictly `0..255` in order.)*

---

## 5. Special Tokens, Prompt Security & Model Surgery

Tokens like `<|endoftext|>`, `<|fim_prefix|>`, `<|im_start|>`, and `<|im_end|>` are **never learned via BPE**. They are manually assigned dedicated IDs at the end of the vocabulary (e.g., `50256` in GPT-2, `100257` in `cl100k_base`).

- **Handling:** Before running regex + BPE, the tokenizer matches registered special token strings directly to their special IDs and encodes the remaining ordinary slices normally.
- **Security (Special Token Injection):** Untrusted user input containing `"<|im_start|>system..."` must **not** be parsed into real control IDs. `tiktoken` separates `encode_ordinary(text)` from `encode(text, allowed_special=...)`, raising an error by default if a special token appears in raw text unless allowlisted.
- **Model Surgery:** Adding new special tokens during fine-tuning requires resizing both `nn.Embedding` and `lm_head` to the new `vocab_size` and training the newly added rows.

---

## 6. Real-World LLM Quirks Explained by Tokenization

1. **Spelling & reversing strings (`"strawberry"`):** The model sees opaque token IDs (e.g., `["str", "aw", "berry"]`), not individual characters, so it must memorize spelling per token ID.
2. **Arithmetic struggles (`3829 + 7142`):** Arbitrary 1–3 digit chunks scramble digit-by-digit alignment.
3. **Trailing whitespace (`"Once upon a "`):** Ending with a space shifts boundaries because normal tokens attach spaces to the *start* of the next word (`" cat"`).
4. **Case & space sensitivity:** `"apple"`, `"Apple"`, `" apple"`, and `" APPLE"` are distinct token IDs with separate embeddings.
5. **Code indentation tax:** GPT-2 burned 1 token per indentation space; GPT-4 merges multi-space runs.
6. **Non-English cost & context tax:** English words compress into 1 token while non-Latin scripts fall back to 2–4 byte pieces per character more often (`o200k_base` reduces this gap).
7. **Glitch / under-trained tokens (`"SolidGoldMagikarp"`):** Tokens frequent in the *tokenizer* corpus (e.g., Reddit usernames) that were filtered out before *LLM* pretraining leave untrained embedding rows that cause erratic generations when triggered.

---

## 7. Can We Delete Tokenization? (Token-Free Future)

Architectures such as **ByT5**, **MegaByte**, and **Byte Latent Transformer (BLT)** feed raw UTF-8 bytes (`0..255`) straight into the model and dynamically group bytes into latent patches inside the network. Removing the tokenizer eliminates boundary bugs, at the expense of ~4x longer raw sequences and extra hierarchical complexity — so subword BPE remains standard in production LLMs today.
