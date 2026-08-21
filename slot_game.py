"""
Slot Game Reel Configuration — core logic module

Corresponds to the rules in DS-HomeWork.md:
- 3x3 screen, 5 winning patterns (4.1~4.5)
- 5 symbols, multipliers {0:0.25, 1:0.55, 2:1, 3:3, 4:5}
- 4.1~4.4 payout = bet x multiplier; 4.5 payout = bet x multiplier x 5
- Target: RTP = 0.95 (expected payout = 95 when bet = 100), win rate >= 0.55

===== Key modeling assumptions used in this file (see README for full derivation) =====
1. The "independent cells" simplifying assumption is used ONLY for stage 1's
   initial-solution search: the 3 visible cells in a column are treated as
   independently sampled from that column's per-symbol probability
   distribution p_c(s), without yet considering the actual symbol order on
   the physical reel. This is only used to quickly produce a "roughly
   correct" starting reel; final correctness is always judged by stage 2's
   exact computation on the actual reel arrays (fixed sequence, reading
   adjacent cells, considering every start position) — see
   `exact_stats_for_reels` and `refine_reels_to_target`.
2. When multiple patterns win on the same spin, payouts are SUMMED across
   all triggered patterns (not just the single highest-paying one). This
   assumption lets RTP be computed by summing each pattern's expected
   payout independently, via linearity of expectation, regardless of
   pattern overlap.
3. Win rate cannot be computed by summing pattern probabilities directly,
   because the 5 patterns overlap on the board (especially the center
   cell). Instead it is computed exactly by enumerating all 5^9 possible
   boards and taking the probability of their union.
"""

import itertools
import json
import os
import numpy as np

# ---------------------------------------------------------------------------
# 1. Basic definitions: symbols, multipliers, the five winning patterns
# ---------------------------------------------------------------------------

SYMBOLS = [0, 1, 2, 3, 4]
MULT = {0: 0.25, 1: 0.55, 2: 1, 3: 3, 4: 5}
BET = 100
TARGET_RTP = 0.95          # i.e. expected payout = BET * TARGET_RTP = 95
TARGET_WIN_RATE = 0.55

# Each pattern is a list of (row, col) cells, row/col start at 0 (0~2)
PATTERNS = {
    "4.1": [(0, 0), (0, 1), (1, 0), (1, 1)],   # top-left 2x2
    "4.2": [(0, 1), (0, 2), (1, 1), (1, 2)],   # top-right 2x2
    "4.3": [(1, 0), (1, 1), (2, 0), (2, 1)],   # bottom-left 2x2
    "4.4": [(1, 1), (1, 2), (2, 1), (2, 2)],   # bottom-right 2x2
    "4.5": [(r, c) for r in range(3) for c in range(3)],  # full 3x3
}
BIG_PATTERN = "4.5"   # the pattern whose payout gets an extra x5 multiplier


def validate_probs(p, name="p"):
    """Check that a per-symbol probability distribution is valid (non-negative, sums to 1)."""
    total = sum(p[s] for s in SYMBOLS)
    assert all(p[s] >= 0 for s in SYMBOLS), f"{name} has a negative probability"
    assert abs(total - 1.0) < 1e-9, f"{name} should sum to 1, got {total}"


# ---------------------------------------------------------------------------
# 2. Closed-form RTP formula (derivation in README)
# ---------------------------------------------------------------------------

def analytical_rtp(p1, p2, p3, bet=BET):
    """
    p1, p2, p3: length-5 dicts or lists, keyed/indexed by symbol (0~4), giving
    that symbol's probability in that column.

    Returns (total expected payout, per-pattern contribution breakdown dict).
    RTP = total expected payout / bet.

    Formula (using linearity of expectation, unaffected by pattern overlap):
      E[4.1] = sum_s p1(s)^2 * p2(s)^2 * bet * mult(s)
      E[4.2] = sum_s p2(s)^2 * p3(s)^2 * bet * mult(s)
      E[4.3] = E[4.1]   (same-column combination, different rows, same formula)
      E[4.4] = E[4.2]
      E[4.5] = sum_s p1(s)^3 * p2(s)^3 * p3(s)^3 * bet * mult(s) * 5
    """
    e_41 = sum(p1[s] ** 2 * p2[s] ** 2 * bet * MULT[s] for s in SYMBOLS)
    e_42 = sum(p2[s] ** 2 * p3[s] ** 2 * bet * MULT[s] for s in SYMBOLS)
    e_43 = e_41
    e_44 = e_42
    e_45 = sum(p1[s] ** 3 * p2[s] ** 3 * p3[s] ** 3 * bet * MULT[s] * 5 for s in SYMBOLS)

    breakdown = {"4.1": e_41, "4.2": e_42, "4.3": e_43, "4.4": e_44, "4.5": e_45}
    total = sum(breakdown.values())
    return total, breakdown


# ---------------------------------------------------------------------------
# 3. Exact win rate (vectorized enumeration)
# ---------------------------------------------------------------------------

def _column_combo_table(p):
    """
    Enumerate all 5^3=125 possible (row0,row1,row2) combinations for a single
    column, along with each combination's joint probability (the 3 rows in a
    column are treated as independent).

    Returns:
      combos: (125, 3) int array, each row is [row0 symbol, row1 symbol, row2 symbol]
      probs:  (125,) array of probabilities
    """
    combos = np.array(list(itertools.product(SYMBOLS, repeat=3)))  # (125, 3)
    probs = np.array([p[a] * p[b] * p[c] for a, b, c in combos])
    return combos, probs


def exact_win_rate(p1, p2, p3):
    """
    Exactly computes P(at least one winning pattern is triggered).

    Approach: split the board into "125 possibilities per column", use numpy
    broadcasting to expand into a 125 x 125 x 125 (~1.95M) probability grid,
    and vectorize the win check across the whole grid — much faster than a
    plain triple Python loop.

    Note: whenever pattern 4.5 (the whole 3x3 all-same-symbol) triggers,
    4.1~4.4 are guaranteed to trigger too (4.5's condition already implies
    each of 4.1~4.4's required cells match). In other words the 4.5 event is
    a subset of 4.1 union 4.2 union 4.3 union 4.4, and does not contribute
    any new probability to the union. All 5 patterns are still checked
    explicitly for correctness/clarity, but this relationship can be used as
    a cross-check.
    """
    c1, pr1 = _column_combo_table(p1)
    c2, pr2 = _column_combo_table(p2)
    c3, pr3 = _column_combo_table(p3)

    n1, n2, n3 = len(c1), len(c2), len(c3)
    prob_grid = pr1[:, None, None] * pr2[None, :, None] * pr3[None, None, :]

    win_mask = np.zeros((n1, n2, n3), dtype=bool)

    for cells in PATTERNS.values():
        vals = []
        for (r, c) in cells:
            if c == 0:
                v = c1[:, r][:, None, None]
            elif c == 1:
                v = c2[:, r][None, :, None]
            else:
                v = c3[:, r][None, None, :]
            vals.append(v)
        eq = np.ones((n1, n2, n3), dtype=bool)
        for v in vals[1:]:
            eq &= (v == vals[0])
        win_mask |= eq

    return float(prob_grid[win_mask].sum())


# ---------------------------------------------------------------------------
# 4. Search for a feasible solution: find p1,p2,p3 satisfying RTP=0.95 and win rate>=0.55
# ---------------------------------------------------------------------------

def probs_from_logits(logits):
    """
    Convert an arbitrary real-valued vector into a valid probability
    distribution via softmax (automatically non-negative and sums to 1),
    so it can be handed to an unconstrained optimizer.

    logits: length-15 array, reshaped to (3,5) -> 3 columns, 5 per-symbol
    logits each.
    Returns: p1, p2, p3 (each a length-5 numpy array)
    """
    logits = np.asarray(logits).reshape(3, 5)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs[0], probs[1], probs[2]


MIN_PROB = 0.03  # each symbol keeps at least this share in every column, to avoid degenerate solutions (a column collapsing to a single symbol)


def objective(logits, rtp_weight=1.0, winrate_weight=2000.0, reg_weight=50.0):
    """
    Optimization objective: RTP must hit 0.95 precisely (equality), win rate
    must be >= 0.55 (inequality — only penalized below the threshold, with
    no extra reward above it, so the search doesn't sacrifice RTP precision
    just to push win rate higher). A regularization term (reg_penalty) also
    penalizes any per-symbol probability falling below MIN_PROB, to avoid
    the optimizer converging on an unnatural degenerate solution where a
    column collapses to a single symbol.

    This is a penalty-function formulation, turning "equality + inequality"
    constraints into a single continuous objective that a generic
    unconstrained optimizer (e.g. Nelder-Mead) can solve.
    """
    p1, p2, p3 = probs_from_logits(logits)
    total_payout, _ = analytical_rtp(p1, p2, p3)
    rtp = total_payout / BET
    win_rate = exact_win_rate(p1, p2, p3)

    rtp_penalty = (rtp - TARGET_RTP) ** 2
    winrate_penalty = max(0.0, TARGET_WIN_RATE - win_rate) ** 2

    reg_penalty = 0.0
    for p in (p1, p2, p3):
        for s in SYMBOLS:
            reg_penalty += max(0.0, MIN_PROB - p[s]) ** 2

    return rtp_weight * rtp_penalty + winrate_weight * winrate_penalty + reg_weight * reg_penalty


def search_feasible_solution(n_restarts=6, maxiter=600, seed=0):
    """
    Try to find a feasible solution using multiple random restarts +
    Nelder-Mead local search.

    A fixed seed makes the result reproducible — the same seed and the same
    code will produce the exact same answer on every rerun.

    Returns the best (p1, p2, p3, rtp, win_rate, loss) found.
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    best = None

    for trial in range(n_restarts):
        x0 = rng.normal(scale=1.2, size=15)
        res = minimize(
            objective, x0, method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-7, "fatol": 1e-12},
        )
        p1, p2, p3 = probs_from_logits(res.x)
        total_payout, _ = analytical_rtp(p1, p2, p3)
        rtp = total_payout / BET
        win_rate = exact_win_rate(p1, p2, p3)

        print(f"[trial {trial}] loss={res.fun:.6f}  RTP={rtp:.4f}  win_rate={win_rate:.4f}")

        if best is None or res.fun < best["loss"]:
            best = {
                "p1": p1, "p2": p2, "p3": p3,
                "rtp": rtp, "win_rate": win_rate, "loss": res.fun,
            }

    return best


# ---------------------------------------------------------------------------
# 5. Convert a probability distribution into an actual reel (integer symbol counts)
# ---------------------------------------------------------------------------

def build_reel(p, reel_length=200, seed=42):
    """
    Convert a probability distribution p into an actual reel array (a list
    of length reel_length, where each symbol appears approximately
    p(s) * reel_length times).

    Uses the largest-remainder method to assign integer counts, ensuring:
    1. The counts sum exactly to reel_length
    2. Any symbol with nonzero probability appears at least once (so
       rounding never drops it to zero)

    seed controls the shuffle — even with identical counts, a different
    shuffle changes the probability that identical symbols land in adjacent
    positions, which in turn has a noticeable effect on the actual
    RTP/win_rate (see README discussion). Pass a different seed to compare
    different orderings.
    """
    raw_counts = {s: p[s] * reel_length for s in SYMBOLS}
    floor_counts = {s: int(np.floor(raw_counts[s])) for s in SYMBOLS}
    remainder = reel_length - sum(floor_counts.values())

    # Distribute the remaining slots to the symbols with the largest fractional part
    fracs = sorted(SYMBOLS, key=lambda s: raw_counts[s] - floor_counts[s], reverse=True)
    counts = dict(floor_counts)
    for s in fracs[:remainder]:
        counts[s] += 1

    # Make sure any symbol with p>0 gets at least 1 slot (a very small
    # probability could otherwise round down to 0)
    for s in SYMBOLS:
        if p[s] > 0 and counts[s] == 0:
            # borrow 1 slot from whichever symbol currently has the most
            donor = max(SYMBOLS, key=lambda x: counts[x])
            counts[donor] -= 1
            counts[s] += 1

    reel = []
    for s in SYMBOLS:
        reel.extend([s] * counts[s])

    rng = np.random.default_rng(seed)
    rng.shuffle(reel)  # randomizes the order (does NOT guarantee no two identical symbols are adjacent — it just shuffles)
    return reel, counts


# ---------------------------------------------------------------------------
# 6. Monte Carlo simulation (two simulation modes, cross-checked against each other)
# ---------------------------------------------------------------------------

def board_has_win(board):
    """Check whether a 3x3 board (board[row][col]) triggers any winning pattern."""
    for cells in PATTERNS.values():
        vals = [board[r][c] for (r, c) in cells]
        if len(set(vals)) == 1:
            return True
    return False


def payout_for_board(board, bet=BET):
    """Total payout for a 3x3 board (payouts from all simultaneously-triggered patterns are summed)."""
    total = 0.0
    for name, cells in PATTERNS.items():
        vals = [board[r][c] for (r, c) in cells]
        if len(set(vals)) == 1:
            s = vals[0]
            mult = MULT[s] * (5 if name == BIG_PATTERN else 1)
            total += bet * mult
    return total


def freq_probs(reel):
    """
    Reverse-engineering utility: given an actual reel array (list of int),
    return each symbol's observed frequency (used as its probability).
    Corresponds to the "given a reel, work backward to probability/RTP/win_rate"
    workflow used for manual worked examples.
    """
    n = len(reel)
    return {s: reel.count(s) / n for s in SYMBOLS}


def _reel_window_table(reel):
    """
    Convert an actual reel array into a compressed representation of "which
    (row0,row1,row2) window each start position maps to, and how often each
    distinct window occurs".

    Key property: there are at most 5^3=125 possible windows (3-cell
    contents), no matter how long the reel is. So the L start positions can
    always be deduplicated into at most 125 distinct windows with
    frequency/L probabilities, without expanding every start position
    individually.
    """
    from collections import Counter

    L = len(reel)
    windows = [(reel[i], reel[(i + 1) % L], reel[(i + 2) % L]) for i in range(L)]
    counts = Counter(windows)
    keys = list(counts.keys())
    arr = np.array(keys)  # shape (n_distinct<=125, 3)
    probs = np.array([counts[k] / L for k in keys])
    return arr, probs


def exact_stats_for_reels(reel1, reel2, reel3):
    """
    Given three actual reel arrays, exactly computes RTP and win_rate for
    this specific arrangement (not a simulated estimate).

    Approach: each reel has at most 125 distinct windows, so each is first
    compressed into a window distribution (`_reel_window_table`), then numpy
    broadcasting expands them into a <=125 x <=125 x <=125 probability grid
    for the exact computation — the cost depends only on the number of
    distinct windows (capped at 125^3 ~= 1.95M), completely independent of
    reel length L. This means the exact value can be computed quickly
    regardless of how long the reels are, with no need to fall back on
    Monte Carlo estimation.
    """
    c1, pr1 = _reel_window_table(reel1)
    c2, pr2 = _reel_window_table(reel2)
    c3, pr3 = _reel_window_table(reel3)

    n1, n2, n3 = len(c1), len(c2), len(c3)
    prob_grid = pr1[:, None, None] * pr2[None, :, None] * pr3[None, None, :]

    mult_lookup = np.array([MULT[s] for s in SYMBOLS])
    payout_grid = np.zeros((n1, n2, n3))
    win_mask = np.zeros((n1, n2, n3), dtype=bool)

    for name, cells in PATTERNS.items():
        vals = []
        for (r, c) in cells:
            if c == 0:
                v = c1[:, r][:, None, None]
            elif c == 1:
                v = c2[:, r][None, :, None]
            else:
                v = c3[:, r][None, None, :]
            vals.append(v)
        eq = np.ones((n1, n2, n3), dtype=bool)
        for v in vals[1:]:
            eq &= (v == vals[0])
        win_mask |= eq

        symbol = vals[0]  # all cells match when triggered, so the first cell's symbol is enough
        pattern_mult = mult_lookup[symbol] * (5 if name == BIG_PATTERN else 1)
        payout_grid = payout_grid + np.where(eq, BET * pattern_mult, 0.0)

    total_payout = float((prob_grid * payout_grid).sum())
    win_prob = float(prob_grid[win_mask].sum())

    return {
        "rtp": total_payout / BET,
        "win_rate": win_prob,
        "n_windows": (n1, n2, n3),
    }


def simulate_iid(p1, p2, p3, n_spins=200_000, seed=0):
    """
    Simulation mode A: exactly follows the modeling assumption — each cell
    is sampled independently from its column's probability distribution.
    This simulation should closely match the analytical_rtp / exact_win_rate
    theoretical values; it is used to verify the code itself is implemented
    correctly.
    """
    rng = np.random.default_rng(seed)
    total_payout = 0.0
    win_count = 0

    cols_p = [p1, p2, p3]
    for _ in range(n_spins):
        board = np.zeros((3, 3), dtype=int)
        for c in range(3):
            weights = [cols_p[c][s] for s in SYMBOLS]
            board[:, c] = rng.choice(SYMBOLS, size=3, p=weights)
        payout = payout_for_board(board)
        total_payout += payout
        if payout > 0:
            win_count += 1

    return {
        "rtp": total_payout / (n_spins * BET),
        "win_rate": win_count / n_spins,
    }


def simulate_actual_reels(reel1, reel2, reel3, n_spins=200_000, seed=1):
    """
    Simulation mode B: uses the actual reel arrays — each spin picks a
    random start position and reads the 3 consecutive cells from there
    (wrapping around at the end of the array).

    This more closely matches the physical "big reel spinning" process
    described in the assignment, and is theoretically not exactly
    equivalent to mode A (independent per-cell sampling) — unless the reel
    is long enough and the shuffle is sufficiently random, the 3 adjacent
    cells in a column will have some correlation (not strictly independent).

    This comparison is kept intentionally: if modes A and B diverge
    significantly, it indicates reel_length is too small or the shuffle
    isn't uniform enough — a point worth discussing in the README and a
    likely interview follow-up question.
    """
    rng = np.random.default_rng(seed)
    reels = [np.array(reel1), np.array(reel2), np.array(reel3)]
    lengths = [len(r) for r in reels]

    total_payout = 0.0
    win_count = 0

    for _ in range(n_spins):
        board = np.zeros((3, 3), dtype=int)
        for c in range(3):
            start = rng.integers(0, lengths[c])
            idx = [(start + r) % lengths[c] for r in range(3)]
            board[:, c] = reels[c][idx]
        payout = payout_for_board(board)
        total_payout += payout
        if payout > 0:
            win_count += 1

    return {
        "rtp": total_payout / (n_spins * BET),
        "win_rate": win_count / n_spins,
    }


REEL_LENGTH = 150           # reel length: fine-grained enough while keeping the number of distinct windows (<=125) small enough for the refine step to run quickly
RTP_EXACT_TOLERANCE = 1e-5  # final acceptance criterion: exact (non-simulated) computation on the actual reels must land within this tolerance of the target RTP
                            # (in practice the greedy local search reliably converges to ~1e-6-level error; 1e-5 leaves a little margin so a run that
                            #  happens to settle on a slightly looser local optimum isn't incorrectly marked as failing)


def refine_reels_to_target(reel1, reel2, reel3, target_rtp=TARGET_RTP,
                            min_win_rate=TARGET_WIN_RATE, max_iters=4000,
                            tol=RTP_EXACT_TOLERANCE, seed=0):
    """
    Runs local search directly on the actual reel arrays (randomly
    perturbing them), using exact_stats_for_reels (exact computation, not
    simulation) as the objective, to push the delivered reels' RTP toward
    0.95 directly — rather than only optimizing under the "independent
    cells" probability model and rounding to an integer reel afterward.

    This step exists to address a real gap: optimizing the probability
    model, rounding, and shuffling does not guarantee the resulting reel's
    exact RTP matches 0.95 (an earlier version only landed within ±0.05,
    not the exact value). Because exact_stats_for_reels is now an
    O(number of distinct windows ^ 3) computation independent of reel
    length, it is fast enough to be called repeatedly while iteratively
    refining the actual reels, without needing millions of Monte Carlo
    trials to estimate the result.

    Approach: on each iteration, randomly pick one reel and perturb it with
    one of two move types, then re-evaluate exactly with
    exact_stats_for_reels. The move is accepted only if it gets closer to
    the target RTP while win_rate stays at or above target (or, if win_rate
    was already below target, at least doesn't get worse); otherwise the
    move is reverted:

    - swap: exchange two positions in the reel (does not change symbol
      counts, only their order)
    - mutate: replace a position directly with a different symbol (this
      does change symbol counts, and can reach RTP values that swap alone
      cannot — testing showed that swap-only search plateaus at a local
      optimum, and adding mutate was necessary to actually converge to
      0.95)

    This is a greedy local search (hill-climbing) that is not guaranteed to
    find the global optimum, but in practice drives the RTP error down to
    ~1e-6 within a reasonable number of iterations.
    """
    rng = np.random.default_rng(seed)
    reels = [list(reel1), list(reel2), list(reel3)]

    def loss(stats):
        win_gap = max(0.0, min_win_rate - stats["win_rate"])
        return abs(stats["rtp"] - target_rtp) + win_gap * 10.0

    stats = exact_stats_for_reels(*reels)
    best_loss = loss(stats)

    for _ in range(max_iters):
        if abs(stats["rtp"] - target_rtp) < tol and stats["win_rate"] >= min_win_rate:
            break

        ridx = int(rng.integers(0, 3))
        L = len(reels[ridx])
        use_mutate = rng.random() < 0.5

        if use_mutate:
            i = int(rng.integers(0, L))
            old_val = reels[ridx][i]
            new_val = int(rng.integers(0, len(SYMBOLS)))
            if new_val == old_val:
                continue
            reels[ridx][i] = new_val
            new_stats = exact_stats_for_reels(*reels)
            new_loss = loss(new_stats)
            if new_loss <= best_loss:
                best_loss = new_loss
                stats = new_stats
            else:
                reels[ridx][i] = old_val  # revert
        else:
            i, j = rng.integers(0, L, size=2)
            if i == j:
                continue
            reels[ridx][i], reels[ridx][j] = reels[ridx][j], reels[ridx][i]
            new_stats = exact_stats_for_reels(*reels)
            new_loss = loss(new_stats)
            if new_loss <= best_loss:
                best_loss = new_loss
                stats = new_stats
            else:
                reels[ridx][i], reels[ridx][j] = reels[ridx][j], reels[ridx][i]  # revert

    return reels[0], reels[1], reels[2], stats


def generate_final_answer(seed=3, reel_length=REEL_LENGTH, refine_iters=10000):
    """
    End-to-end pipeline:
      1. Search for an initial feasible solution under the "independent cells"
         probability model (search_feasible_solution)
      2. Convert it into an integer-count initial reel array (build_reel)
      3. Run local search directly on the actual reels to converge on the
         exact RTP=0.95 target (refine_reels_to_target)
      4. Exactly verify the final reels with exact_stats_for_reels (not a
         simulated estimate)

    The probability model (step 1) is only used to produce a "roughly
    correct" initial reel; final correctness is always judged by step 4's
    exact computation on the actual reels.
    """
    best = search_feasible_solution(n_restarts=6, maxiter=600, seed=seed)

    reel1, counts1 = build_reel(best["p1"], reel_length=reel_length, seed=101)
    reel2, counts2 = build_reel(best["p2"], reel_length=reel_length, seed=102)
    reel3, counts3 = build_reel(best["p3"], reel_length=reel_length, seed=103)

    reel1, reel2, reel3, refined_stats = refine_reels_to_target(
        reel1, reel2, reel3, max_iters=refine_iters, seed=seed,
    )

    # refine_reels_to_target's "mutate" move changes the actual symbol
    # counts on the reel, so the counts1/counts2/counts3 computed by
    # build_reel earlier may be stale after refinement. Recompute them
    # directly from the final delivered reel arrays so counts always match
    # reels.
    counts1 = {s: reel1.count(s) for s in SYMBOLS}
    counts2 = {s: reel2.count(s) for s in SYMBOLS}
    counts3 = {s: reel3.count(s) for s in SYMBOLS}

    return {
        "probabilities": {"p1": best["p1"], "p2": best["p2"], "p3": best["p3"]},
        "iid_model_theoretical": {"rtp": best["rtp"], "win_rate": best["win_rate"]},
        "reels": {"reel1": reel1, "reel2": reel2, "reel3": reel3},
        "counts": {"reel1": counts1, "reel2": counts2, "reel3": counts3},
        "exact": refined_stats,
    }


def _to_native(obj):
    """Convert numpy types into plain Python types that json.dump can serialize."""
    if isinstance(obj, dict):
        return {_to_native(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def write_final_answer_json(result, output_path=None):
    """
    Write the result of generate_final_answer() to output/final_answer.json,
    with the same field structure as the delivered file in this repo
    (target/iid_model_theoretical/exact/probabilities/reel_symbol_counts/reels).
    """
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "output", "final_answer.json"
        )

    out = {
        "target": {
            "rtp": TARGET_RTP,
            "win_rate_min": TARGET_WIN_RATE,
            "rtp_exact_tolerance": RTP_EXACT_TOLERANCE,
        },
        "iid_model_theoretical": result["iid_model_theoretical"],
        "exact": result["exact"],
        "probabilities": result["probabilities"],
        "reel_symbol_counts": result["counts"],
        "reels": result["reels"],
    }
    out = _to_native(out)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)

    return output_path


if __name__ == "__main__":
    result = generate_final_answer()

    print("=== IID probability model theoretical values (used only as the initial-solution search target, not the final acceptance criterion) ===")
    print("RTP =", round(result["iid_model_theoretical"]["rtp"], 4))
    print("win_rate =", round(result["iid_model_theoretical"]["win_rate"], 4))

    print()
    print("=== Actual reels: exact-computation acceptance check (not a simulated estimate) ===")
    exact = result["exact"]
    rtp_ok = abs(exact["rtp"] - TARGET_RTP) < RTP_EXACT_TOLERANCE
    win_ok = exact["win_rate"] >= TARGET_WIN_RATE
    print(f"RTP = {exact['rtp']:.8f}  (target {TARGET_RTP}, tolerance {RTP_EXACT_TOLERANCE})  {'PASS' if rtp_ok else 'FAIL'}")
    print(f"win_rate = {exact['win_rate']:.8f}  (target >= {TARGET_WIN_RATE})  {'PASS' if win_ok else 'FAIL'}")

    print()
    print("=== Final reel arrays ===")
    for name, reel in result["reels"].items():
        print(f"{name} (length {len(reel)}):", reel)

    out_path = write_final_answer_json(result)
    print()
    print(f"=== Wrote {out_path} ===")
