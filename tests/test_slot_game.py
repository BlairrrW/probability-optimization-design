"""
Basic tests for slot_game.py.

Coverage:
- Correctness of the probability-validation function
- RTP / win_rate formulas against known boundary cases
- Correctness of the reel conversion (build_reel)
- Correctness of win detection / payout computation
- Consistency between the reverse-engineering utility (freq_probs) and
  exact enumeration (exact_stats_for_reels)

How to run: from the repo root, run `pytest`
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np

import slot_game as sg


# ---------------------------------------------------------------------------
# validate_probs
# ---------------------------------------------------------------------------

def test_validate_probs_accepts_valid_distribution():
    p = {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
    sg.validate_probs(p)  # should not raise


def test_validate_probs_rejects_wrong_sum():
    p = {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.0, 4: 0.0}
    with pytest.raises(AssertionError):
        sg.validate_probs(p)


def test_validate_probs_rejects_negative():
    p = {0: -0.1, 1: 0.3, 2: 0.3, 3: 0.3, 4: 0.2}
    with pytest.raises(AssertionError):
        sg.validate_probs(p)


# ---------------------------------------------------------------------------
# analytical_rtp / exact_win_rate — known boundary cases
# ---------------------------------------------------------------------------

def test_all_symbol_same_gives_certain_win():
    """
    If all three columns are 100% guaranteed to show the same symbol, every
    spin is guaranteed to trigger every pattern, so win_rate should be
    exactly 1.0.
    """
    p = {0: 0.0, 1: 0.0, 2: 1.0, 3: 0.0, 4: 0.0}
    wr = sg.exact_win_rate(p, p, p)
    assert wr == pytest.approx(1.0, abs=1e-9)


def test_all_symbol_same_gives_known_rtp():
    """
    When all three columns are guaranteed to be symbol 2 (multiplier 1),
    every spin is guaranteed to trigger 4.1~4.4 (each paying 100x1) and 4.5
    (paying 100x1x5), so the expected payout should be exactly
    100*1*4 + 100*1*5 = 900, i.e. RTP = 9.0.
    """
    p = {0: 0.0, 1: 0.0, 2: 1.0, 3: 0.0, 4: 0.0}
    total, breakdown = sg.analytical_rtp(p, p, p)
    assert total == pytest.approx(900.0, rel=1e-9)
    assert total / sg.BET == pytest.approx(9.0, rel=1e-9)


def test_zero_probability_symbol_never_wins():
    """
    If all three columns are guaranteed to be symbol 0, the win rate should
    still be 1.0 (the rules don't exclude low-multiplier symbols), but RTP
    should be much lower than the symbol-2 case, since symbol 0 has the
    lowest multiplier.
    """
    p = {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    total, _ = sg.analytical_rtp(p, p, p)
    assert total / sg.BET == pytest.approx(9.0 * 0.25, rel=1e-9)


def test_win_rate_between_zero_and_one():
    p1 = {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
    p2 = {0: 0.3, 1: 0.3, 2: 0.2, 3: 0.1, 4: 0.1}
    p3 = {0: 0.1, 1: 0.1, 2: 0.3, 3: 0.3, 4: 0.2}
    wr = sg.exact_win_rate(p1, p2, p3)
    assert 0.0 <= wr <= 1.0


# ---------------------------------------------------------------------------
# build_reel
# ---------------------------------------------------------------------------

def test_build_reel_length_matches():
    p = {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2}
    reel, counts = sg.build_reel(p, reel_length=137)
    assert len(reel) == 137
    assert sum(counts.values()) == 137


def test_build_reel_nonzero_prob_gets_at_least_one_slot():
    p = {0: 0.001, 1: 0.001, 2: 0.001, 3: 0.001, 4: 0.996}
    reel, counts = sg.build_reel(p, reel_length=20)
    for s in sg.SYMBOLS:
        if p[s] > 0:
            assert counts[s] >= 1


def test_build_reel_is_reproducible_with_same_seed():
    p = {0: 0.35, 1: 0.30, 2: 0.20, 3: 0.10, 4: 0.05}
    reel_a, _ = sg.build_reel(p, reel_length=100, seed=7)
    reel_b, _ = sg.build_reel(p, reel_length=100, seed=7)
    assert reel_a == reel_b


# ---------------------------------------------------------------------------
# board_has_win / payout_for_board
# ---------------------------------------------------------------------------

def test_payout_for_no_win_board_is_zero():
    board = [[0, 1, 2], [3, 4, 0], [1, 2, 3]]
    assert sg.board_has_win(board) is False
    assert sg.payout_for_board(board) == 0.0


def test_payout_for_top_left_2x2_win():
    # (0,0)(0,1)(1,0)(1,1) are all symbol 3 (multiplier 3) -> triggers 4.1
    board = [[3, 3, 0], [3, 3, 1], [2, 4, 0]]
    assert sg.board_has_win(board) is True
    assert sg.payout_for_board(board) == pytest.approx(sg.BET * sg.MULT[3])


def test_payout_for_full_grid_win_sums_all_triggered_patterns():
    """
    When all 9 cells are the same symbol, 4.1~4.4 (each their own 2x2
    sub-area) and 4.5 (the whole 3x3) trigger simultaneously — under this
    project's "sum every triggered pattern" payout rule, the total payout
    is 4x(100 x mult) + (100 x mult x 5).
    """
    board = [[4, 4, 4], [4, 4, 4], [4, 4, 4]]
    expected = 4 * (sg.BET * sg.MULT[4]) + sg.BET * sg.MULT[4] * 5
    assert sg.payout_for_board(board) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# freq_probs / exact_stats_for_reels — reverse-engineering consistency
# ---------------------------------------------------------------------------

def test_freq_probs_sums_to_one():
    reel = [0, 1, 1, 2, 3, 4]
    p = sg.freq_probs(reel)
    assert sum(p.values()) == pytest.approx(1.0)


def test_exact_stats_matches_manual_case():
    """
    When all three reels contain only a single symbol, every start position
    reads the same window (2,2,2), so the exact computation should exactly
    match the analytical formula, and there should be exactly 1 distinct
    window (regardless of reel length).
    """
    reel = [2] * 5  # 5 cells, all symbol 2
    stats = sg.exact_stats_for_reels(reel, reel, reel)
    assert stats["win_rate"] == pytest.approx(1.0)
    assert stats["rtp"] == pytest.approx(9.0, rel=1e-9)
    assert stats["n_windows"] == (1, 1, 1)


def test_exact_stats_independent_of_reel_length_when_uniform():
    """
    exact_stats_for_reels should be an exact computation independent of
    reel length — for the same symbol ratio, whether the reel length is 5
    or 500, the number of distinct windows should be the same, and the
    computed RTP/win_rate should match (verified here with the simple case
    of a reel containing a single repeated symbol).
    """
    short_reel = [3] * 5
    long_reel = [3] * 500
    short_stats = sg.exact_stats_for_reels(short_reel, short_reel, short_reel)
    long_stats = sg.exact_stats_for_reels(long_reel, long_reel, long_reel)
    assert short_stats["rtp"] == pytest.approx(long_stats["rtp"], rel=1e-9)
    assert short_stats["win_rate"] == pytest.approx(long_stats["win_rate"], rel=1e-9)


# ---------------------------------------------------------------------------
# Final answer — exact acceptance check on the "actual delivered reels"
# (slower; marked as slow, still runs by default but can be skipped with
# -m "not slow")
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_generate_final_answer_meets_exact_targets():
    """
    The final reels produced by the end-to-end pipeline are verified with
    an exact (not simulated) computation to confirm RTP and win_rate both
    meet the target. This is the sole basis for judging this project's
    correctness.
    """
    result = sg.generate_final_answer(seed=3, reel_length=150, refine_iters=10000)
    exact = result["exact"]
    assert abs(exact["rtp"] - sg.TARGET_RTP) < sg.RTP_EXACT_TOLERANCE
    assert exact["win_rate"] >= sg.TARGET_WIN_RATE


@pytest.mark.slow
def test_delivered_output_json_meets_exact_targets():
    """
    Loads output/final_answer.json directly (the actual delivered reel
    arrays) and re-runs exact_stats_for_reels on them, to confirm that the
    file actually being submitted passes acceptance — not just some single
    run's in-memory result.
    """
    import json

    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output", "final_answer.json",
    )
    with open(output_path) as f:
        data = json.load(f)

    reels = data["reels"]
    stats = sg.exact_stats_for_reels(reels["reel1"], reels["reel2"], reels["reel3"])

    assert abs(stats["rtp"] - sg.TARGET_RTP) < sg.RTP_EXACT_TOLERANCE
    assert stats["win_rate"] >= sg.TARGET_WIN_RATE


def test_delivered_output_json_counts_match_actual_reels():
    """
    The reel_symbol_counts recorded in output/final_answer.json must
    exactly match the actual symbol counts of the reels array in the same
    file, so that counts can never be a stale pre-refinement value that no
    longer matches the delivered reels.
    """
    import json
    from collections import Counter

    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output", "final_answer.json",
    )
    with open(output_path) as f:
        data = json.load(f)

    reels = data["reels"]
    counts = data["reel_symbol_counts"]

    for key in ("reel1", "reel2", "reel3"):
        actual_counts = dict(Counter(reels[key]))
        recorded_counts = {int(k): v for k, v in counts[key].items()}
        for s in sg.SYMBOLS:
            assert recorded_counts.get(s, 0) == actual_counts.get(s, 0), (
                f"{key} symbol {s}: recorded={recorded_counts.get(s, 0)} "
                f"actual={actual_counts.get(s, 0)}"
            )
