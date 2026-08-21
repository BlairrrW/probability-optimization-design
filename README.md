# Slot Game Reel Configuration

Design a valid 3x3 slot game reel configuration satisfying:

- **RTP (Return to Player) = 0.95** (betting 100 units, expected return = 95 units)
- **Win rate >= 0.55**
- 5 winning patterns (4 corner 2x2 patterns + 1 full 3x3 pattern)
- 5 symbols, with multipliers `{0: 0.25, 1: 0.55, 2: 1, 3: 3, 4: 5}`

**Final configuration**
- Exact RTP: 0.95000178
- Exact win rate: 0.67017
- Verification: exhaustive evaluation of all unique 3-cell reel windows (see "Acceptance criteria" below)

> **Key assumption (not explicitly stated by the assignment, chosen for this project)**:
> if a single spin triggers more than one pattern at the same time, payouts
> from **all** triggered patterns are **summed**, rather than paying only the
> single highest-paying pattern. Details and rationale in "Modeling
> assumptions" below.

## Project structure

```
.
├── README.md                  # this file: problem statement, assumptions, derivation, results
├── slot_game.py                # core logic: importable, testable, and runnable standalone
├── slot_game_notebook.ipynb    # step-by-step derivation and walkthrough (imports slot_game.py)
├── requirements.txt
├── pytest.ini
├── tests/
│   └── test_slot_game.py       # unit tests, including exact acceptance tests on the delivered reels
└── output/
    └── final_answer.json       # final answer (probabilities, reel arrays, exact acceptance results)
```

`slot_game.py` is the single source of truth for all logic — it can be
imported, tested, and also run directly (`python3 slot_game.py`) to
reproduce the final answer. `slot_game_notebook.ipynb` imports
`slot_game.py` and walks through the derivation and intermediate results
step by step; it is meant to be read alongside this README.

## Modeling assumptions

The assignment does not fully specify the following points. These are the
assumptions this project makes, and why:

1. **The reel is a finite, discrete array**: a reel is a fixed-length
   integer array. Each spin randomly picks a start position, and reads 3
   consecutive cells from there (wrapping around to the beginning if it
   runs past the end of the array). This is the most direct concretization
   of the assignment's "big reel" description.

2. **When multiple patterns win simultaneously, payouts are summed**: a
   single spin can trigger more than one pattern at once (especially since
   the center cell is shared by all 5 patterns). This project sums the
   payout from every triggered pattern, rather than paying only the single
   highest-paying one. This choice keeps the RTP derivation mathematically
   clean, since it lets RTP be computed by summing each pattern's expected
   payout directly via linearity of expectation. If the grading criteria
   use a different rule, the `payout_for_board` function would need to be
   rewritten accordingly.

## Solution method: two stages

### Stage 1: search for an initial solution under a simplified "independent cells" probability model (starting point only)

Abstract each reel column as a per-symbol probability distribution
`p_c(s)`, assuming the 3 visible cells in a column are sampled
independently (ignoring the actual symbol order on the physical reel).
Under this simplification:

```
E[4.1] = sum_s p1(s)^2 p2(s)^2 x 100 x mult(s)      (top-left 2x2, columns 1+2)
E[4.2] = sum_s p2(s)^2 p3(s)^2 x 100 x mult(s)      (top-right 2x2, columns 2+3)
E[4.3] = E[4.1]                                      (bottom-left 2x2, same column pair, same formula)
E[4.4] = E[4.2]                                      (bottom-right 2x2, same column pair, same formula)
E[4.5] = sum_s p1(s)^3 p2(s)^3 p3(s)^3 x 100 x mult(s) x 5   (the full 3x3)
RTP = (2*E[4.1] + 2*E[4.2] + E[4.5]) / 100
```

Win rate cannot be summed directly since the 5 patterns overlap
(especially at the center cell); instead it is computed exactly using
numpy vectorization over all 125 `(row0,row1,row2)` combinations per
column, i.e. a grid of 5^3 x 5^3 x 5^3 = **1,953,125** combinations, giving
the exact probability of "at least one pattern triggers" (`exact_win_rate`).

Softmax parameterization + a penalty function + multiple random restarts +
Nelder-Mead search is used to find a set of `p1,p2,p3`
(`search_feasible_solution`), which is then converted into an initial
integer-count reel array via the largest-remainder method (`build_reel`,
followed by a shuffle to randomize the order — a plain shuffle only
randomizes the arrangement; it does not guarantee that no two identical
symbols end up adjacent).

**The probability/RTP computed at this stage is only an initial solution,
not the final correctness criterion** — because "assuming independent
cells" and "an actual fixed-sequence reel, reading adjacent cells" are two
different models. After rounding to an integer reel, the actual RTP will
not exactly equal this model's theoretical value, which is why stage 2
below is the authoritative check.

### Stage 2: exact computation and local search directly on the actual reels, converging on the real target

What actually determines correctness is an exact computation performed on
the **actual reel arrays** (fixed sequence, reading adjacent cells,
considering every possible start position) — not stage 1's simplified
model. The final acceptance check is performed on the discrete reel strips
directly; this avoids relying on an IID approximation or Monte Carlo
estimates for the submitted configuration.

**How the exact computation stays independent of reel length**: a reel of
length L has L possible start positions, but each start position maps to
one of at most 5^3=125 possible "windows" (the contents of row0,row1,row2).
By deduplicating the L start positions by window content and counting each
window's frequency/L as its probability, the enumeration cost for the
three columns is compressed from `L1 x L2 x L3` (which explodes as reel
length grows) down to `min(L1,125) x min(L2,125) x min(L3,125)` (capped
at 1,953,125, completely independent of reel length). The exact RTP and
win_rate can then be computed in one shot with the same numpy
vectorization approach as stage 1 (`exact_stats_for_reels`).

With this fast, exact evaluation function available, local search can be
run directly on the actual reels (`refine_reels_to_target`): repeatedly
pick a reel at random, either swap two positions or replace one position
with a different symbol, re-evaluate exactly, and accept the move only if
it gets closer to RTP=0.95 (while win_rate stays >= 0.55) — otherwise
revert. This is a greedy hill-climbing search, repeated until the RTP is
within the acceptance tolerance or the iteration limit is reached.

## Acceptance criteria

**The correctness of the final delivered content is always judged by an
exact computation on the actual reel arrays (`exact_stats_for_reels`),
never by a simulated estimate.** Acceptance criteria:

- `|RTP - 0.95| < 1e-5` (in practice the local search reliably converges to
  ~1e-6-level error)
- `win_rate >= 0.55`

Monte Carlo simulation (`simulate_iid` / `simulate_actual_reels`) is kept
in the code purely as a cross-validation tool, to check that the exact
computation functions themselves are implemented correctly — it is not
used as the final acceptance criterion.

Because a finite reel configuration induces a discrete set of attainable
RTP values, this project uses an explicit tolerance of `1e-5` rather than
requiring mathematical equality to 0.95.

## Final results

(seed=3, reel_length=150; full values in `output/final_answer.json`)

| Metric | Target | Actual reel exact value (`exact_stats_for_reels`) |
|---|---|---|
| RTP | 0.95 | 0.95000178 (error 1.78e-6) |
| win_rate | >= 0.55 | 0.67017 |

Both criteria pass, and both are **exact computations** on the actual reel
arrays, not simulated estimates.

## How to run

Using a virtual environment (venv) is recommended, to isolate dependencies
and avoid results drifting due to an uncertain local `python3` environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Run the core logic directly: reproduces the full pipeline, prints the
# final answer, and overwrites output/final_answer.json
.venv/bin/python slot_game.py

# Run the tests
.venv/bin/python -m pytest                # all tests
.venv/bin/python -m pytest -m "not slow"  # fast unit tests only
```

Or open `slot_game_notebook.ipynb` (Jupyter / VS Code / Google Colab all
work) and run it cell by cell to see the full derivation and intermediate
results.

