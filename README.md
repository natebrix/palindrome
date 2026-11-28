# palindrome

How many distinct phrases can one palindromic sentence hold, and how short can
such a sentence be?

The setting is Peter Norvig's [palindrome dictionary](https://norvig.com/palindrome.html)
of noun phrases (`npdict.txt`) and Roland Meertens's 2018 post
[World's longest palindrome?](https://meertens.dev/blog/worlds-longest-palindrome/),
which builds a sentence of 64,810 distinct phrases and says it is safe to assume
that no more can be included. This repository settles both questions exactly —
using only the open-source solver HiGHS to find the optimal sentence, and a
standalone zero-trust Python verifier (no solver required) to certify the lower
bound in exact arbitrary-precision integer arithmetic.

For the idea, the formulation and the pictures, read the two standalone
explainers:

- [`docs/explainer/explainer.html`](docs/explainer/explainer.html) — the puzzle,
  the leftover-state graph, the postman linear program, parity cuts and the
  shortest complete sentence.
- [`docs/explainer/how_it_works.html`](docs/explainer/how_it_works.html) — how
  HiGHS alone finds the 814,403-letter sentence and proves it optimal with an
  independently checkable exact-integer certificate.

## Results

A sentence is a sequence of dictionary phrases, repeats allowed, whose letters
read the same in both directions. A phrase's key is its text lowercased with
non-word characters removed, as in Norvig's and Meertens's code (so digits stay).

| | Phrases | Distinct | Letters |
|---|---|---|---|
| Meertens's published sentence | 954,401 | 64,810 | 4,836,010 |
| Greedy sentence, `build.py` | 309,748 | 64,811 | 1,406,982 |
| LP rounding, `shortest.py` | — | 64,811 | 815,407 |
| LP rounding after parity cuts, `shortest.py --cuts` | — | 64,811 | 814,515 |
| **Shortest complete sentence, `solve_optimal.py` (HiGHS only)** | **153,663** | **64,811** | **814,403** |
| **Certified lower bound, `verify_proof.py` (exact integer arithmetic)** | | | **814,403** |
| Lower bound, all flows (941 parity + 165 MIR cuts) | | | 814,402 |
| Lower bound, even-length flows (same cuts, 709 odd returns closed) | | | 814,406 |
| Lower bound, LP with 941 heuristic parity cuts, `cuts.py` | | | 814,366 |
| Lower bound, linear program alone, `lp.py` | | | 813,106 |
| Floor: each includable phrase once | 64,811 | 64,811 | 488,137 |

- The dictionary has 125,512 distinct keys. Exactly 64,811 of them appear in at
  least one palindromic sentence, and a single sentence can hold all of them.
  The other 60,701 can appear in none.
- Meertens's sentence lacks one includable phrase, "M2M".
- The shortest sentence that holds all 64,811 has **814,403 letters**, and both
  ends of the proof are verified independently without trusting any solver:
  - **Upper bound**: [`sentences/shortest_814403.txt`](sentences/shortest_814403.txt)
    (153,663 phrases, 814,403 letters, built by HiGHS via `solve_optimal.py`),
    checked by reversing the string and verifying every phrase (`check_sentence.py`).
  - **Lower bound**: [`proof/bound_814403.pkl.gz`](proof/bound_814403.pkl.gz)
    (712 KB), verified from first principles in ~5 seconds by `verify_proof.py`
    using exact arbitrary-precision Python integer arithmetic and zero solver calls.

Letters here are key characters. Meertens's post's figure of 5,813,576 also
counts commas and other punctuation.

## How it works

### 1. The leftover-state graph

Build a sentence from the outside in, always adding the next word to the side
that is behind, and to the left on a tie. The state is the unmatched leftover:

- `E`: both sides are level.
- `(L, s)`: the left is ahead by `s`, a suffix of the last word placed there.
- `(R, p)`: the right is ahead by `p`, a prefix of the last word placed there.

An arc places one word. A state accepts when its leftover is itself a
palindrome. Every palindromic sentence is exactly one walk from `E` to an
accepting state, and every such walk is a sentence. For `npdict.txt` the graph
has 716,216 states and 1,263,316 arcs.

A word is includable when it labels an arc whose head can still reach an
accepting state. One sentence holds them all because, if `T` is a palindromic
sentence, then `T T` is one too and is level in the middle: every includable
word lies on a closed walk through `E`, and closed walks through `E` nest.
`count.py` checks this on the data directly: the 135,455 states that can finish
form a single strongly connected component.

### 2. The postman LP and parity cuts

A complete sentence is a walk in the graph that uses every includable word at
least once, and its length is the sum of the letters on its arcs. `lp.py` solves
the linear relaxation on the 135,455 live states:

- a flow on each of 426,676 arcs, at a cost of the word's letters;
- flow in equals flow out at every state;
- for each of the 64,811 includable words, at least one unit of flow over the
  arcs it labels;
- 903 free return arcs from the accepting states to `E`, carrying at most one
  unit between them, which close the single walk.

Its optimum is 813,105.25 (lower bound 813,106). Most of the integrality gap
comes from half-unit loops: a palindromic phrase like `"ababa"` goes
`E -> (L, ababa) -> E` using `"ababa"` on both arcs, so the LP sends half a unit
around the loop to cover the word once for 5 letters instead of 10.

A parity cut takes a set `S` of states and an odd set `W` of words, adds the
covering rows of `W` to the flow balance of `S`, halves, and rounds up:

    x(arcs labelled by W that do not leave S)
      + x(arcs into S not labelled by W)        >= (|W| + 1) / 2

`cuts.py` finds violated parity cuts via contraction and a linear system over
GF(2). Solving the base LP once with HiGHS's interior point method (~40s) and
warm-starting subsequent rounds with dual simplex (`~5-15s` per round instead of
cold IPM) adds 941 heuristic parity cuts in 8 rounds, lifting the LP from
813,105.25 to 814,365.11 in ~2 minutes.

### 3. Exact-integer MIR cuts and length parity

To close the remaining gap — and to do so with cuts that can be checked without
trusting a solver — `solve_optimal.py` extracts Mixed-Integer Rounding (MIR)
cuts directly from HiGHS's optimal simplex basis in the same session:

1. For each fractional basic variable, read its sparse basis inverse row
   `u = B^{-T} e_p` via `getBasicVariables()` and `getBasisInverseRowSparse(p)`.
2. Quantize the row multipliers to exact rationals over a common integer
   denominator `D`, keeping `>=` multipliers nonnegative and `<=` multipliers
   nonpositive, and aggregate the original rows into an exact integer inequality
   `sum_j num_j * x_j >= rhs_num` (divided by `D`).
3. Write `num_j = q_j * D + r_j` and `rhs_num = q_0 * D + r_0` (`0 < r_0 < D`).
   Because every `x_j` is a nonnegative integer, the MIR inequality multiplies
   through cleanly into an exact integer cut:

       sum_j (r_0 * q_j + min(r_0, r_j)) * x_j >= r_0 * (q_0 + 1)

Six rounds of these cuts add 165 sparse exact-integer inequalities (median
support 117 arcs, maximum coefficient 276; 81 combine earlier parity cuts and 10
are rank >= 2 building on earlier MIR cuts), lifting the LP straight from
814,365.11 to **814,401.5000** in ~55 seconds — proving every complete sentence
has at least **814,402** letters (so every odd-length sentence has at least
**814,403**).

To rule out 814,402 (an even length), observe that placing any word changes the
leftover length by its own length modulo 2:
`(len(word) - len(tail) - len(head)) % 2 == 0` holds on all 426,676 arcs.
Summing around a closed flow cancels every intermediate state, so a sentence's
length has the same parity as the leftover its return arc leaves from. Closing
the 709 return arcs from odd-length leftovers in the **same HiGHS session**
resolves by warm-started dual simplex in **1 second** — with zero extra cuts —
to **814,405.0000**, proving every even-length complete sentence has at least
**814,406** letters.

Together, the two exact dual bounds prove that **no complete palindromic
sentence has fewer than 814,403 letters**, generated from cold start in ~3
minutes.

### 4. Zero-trust verification (`verify_proof.py`)

`verify_proof.py` imports no LP or MIP solver (`highspy` is not even imported).
Given only `data/npdict.txt` and `proof/bound_814403.pkl.gz` (712 KB), it
independently checks in ~5 seconds:

1. Length parity on all 426,676 arcs.
2. Every one of the 941 parity cuts reconstructed from scratch from `(S, W)`.
3. Every one of the 165 MIR cuts replayed from its saved integer multipliers in
   arbitrary-precision Python `int` arithmetic.
4. Exact integer dual feasibility `Q * c - A^T y_int >= 0` (`Q = 10^6`) across
   all 427,579 columns for both the all-flow and even-flow duals (with a
   rigorous Neumaier-Shcherbina error bound if any column were negative; in fact
   **0 columns** have negative reduced cost on either model):
   - All flows: exact dual = **814,401.500000** (`>= 814,402`, odd `>= 814,403`).
   - Even flows: exact dual = **814,405.000000** (even `>= 814,406`).

### 5. Finding 814,403 with HiGHS alone

Global reduced-cost fixing cannot shrink the full 427,579-column MIP because
every level palindrome `X X^R` has a mirror `X^R X` swapping left and right
placements at the exact same cost, giving all 64,811 words at least two
zero-cycle-reduced-cost arcs. Conversely, pinning settled words from the old
814,391 LP left 236–332 unsettled words and stalled at 814,455 because the LP
was still 12.26 letters below optimal.

Starting from the **814,401.5000** MIR LP changes everything:

- **Consensus pinning**: Pinning words settled identically across the optimal
  MIR vertices (`x[j] >= 1`, leaving all 427,579 arcs free for continuous glue
  flow and keeping all 1,106 cuts) leaves only ~124 unsettled words. Round 1 in
  HiGHS hits **814,407** in 8 nodes (~76s).
- **Complementary-slackness X-ray**: Against the 814,401.5000 dual, the exact
  gap `cost(x) - 814,401.5` decomposes into nonnegative arc, word-cover, return
  and cut slack penalties. At 814,407, 100% of the 5.50-letter gap sits on just
  **6 words** out of 64,811 (at 814,405, just **5 words**; at the optimal
  814,403 sentence, only **3 placements** — `"a rail"`, `"Nebr."`, and
  `"a panda"` at `0.5` each — carry the irreducible 1.50-letter gap).
- **Focused unpinning with odd-parity cutoff**: Unpinning a degree-bounded
  neighborhood around those 5–6 penalized words (skipping giant hub states like
  `E` and `(R, a)`), using an **objective cutoff** instead of a MIP start (to
  avoid HiGHS 1.16's near-optimal start presolve bug), and closing even-leftover
  returns once the cutoff is below the certified even bound (`814,406`) walks
  `814,407 -> 814,405 -> 814,403` in a few minutes (17 nodes in the final
  round).

The entire cold-start run — base LP, parity cuts, MIR cuts, exact-integer
verification, primal search to 814,403, and final sentence reversal check —
completes in ~12 minutes on a 10-core Apple Silicon laptop using HiGHS 1.16
alone.

## Running it

Fetch Norvig's dictionary first (it is not kept in this repository):

```bash
mkdir -p data && curl -L -o data/npdict.txt https://norvig.com/npdict.txt
```

Verify the optimal sentence and its zero-trust exact-integer proof immediately
(no LP/MIP solver required — only `numpy` for `verify_proof.py`, stdlib only for
`check_sentence.py` and `count.py`):

```bash
python3 count.py
python3 check_sentence.py sentences/shortest_814403.txt
python3 verify_proof.py proof/bound_814403.pkl.gz --sentence sentences/shortest_814403.txt
```

To reproduce the entire solve and proof from scratch using HiGHS:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python solve_optimal.py --out out/optimal_palindrome.txt
```

To run the individual building blocks or unit tests:

```bash
python3 build.py                      # greedy baseline (1,406,982 letters)
.venv/bin/python lp.py --solver ipm   # base LP lower bound (813,106 letters)
.venv/bin/python cuts.py --rounds 8   # heuristic parity cuts (814,366 letters)
.venv/bin/python shortest.py          # LP rounding baseline

python3 test_bruteforce.py            # graph walks == brute force (400 dicts)
.venv/bin/python test_lp.py           # LP, parity cuts, rounding vs exact (150 dicts)
.venv/bin/python test_proof.py        # MIR cuts & exact-integer verifier vs exact (150 dicts)
```

To rebuild both explainer pages from the data (requires Node and
`npm install --prefix docs/explainer` once for Temml):

```bash
.venv/bin/python docs/explainer/build.py
.venv/bin/python docs/explainer/build_how_it_works.py
```

## Files

| File | Purpose |
|---|---|
| `palgraph.py` | Leftover-state graph: construction, backward reachability, strongly connected components |
| `count.py` | Exact count of includable phrases (64,811 of 125,512) and SCC check |
| `build.py` | Greedy complete palindrome baseline (1,406,982 letters, stdlib only) |
| `check_sentence.py` | Independent palindrome & completeness checker |
| `lp.py` | Base postman LP formulation and HiGHS wrapper |
| `cuts.py` | Heuristic GF(2) parity-cut separator and warm-started cutting-plane loop |
| `shortest.py` | Flow reconstruction helpers (Hierholzer, component joining, pinning) and LP rounding |
| `solve_optimal.py` | End-to-end HiGHS-only solver: parity + exact-integer MIR cuts, even-length bound, complementary-slackness unpinning to 814,403 |
| `verify_proof.py` | Standalone zero-trust exact-integer verifier for lower-bound certificates (no solver imported) |
| `sentences/shortest_814403.txt` | Provably shortest complete sentence: 153,663 phrases, 64,811 distinct, 814,403 letters (built by HiGHS) |
| `proof/bound_814403.pkl.gz` | Exact-integer lower-bound certificate (941 parity + 165 MIR cuts and quantized duals, 712 KB) |
| `docs/explainer/` | Standalone explainers (`explainer.html` and `how_it_works.html`) and their data-verified build scripts |
| `test_bruteforce.py` | Checks graph walks against brute-force enumeration on small random dictionaries |
| `test_lp.py` | Checks LP bound, parity cuts and rounding against exact Dijkstra on small random dictionaries |
| `test_proof.py` | Checks MIR cut extraction and zero-trust exact-integer verification against exact Dijkstra |
