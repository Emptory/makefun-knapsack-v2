#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for the make.fun bounty
"0/1 Knapsack Blitz: Fastest Solver Wins".

Harness mode: reads every /input/<id>.in and writes /output/<id>.out.
Local mode:   main.py <in> <out>.

Python 3.13, standard library only. Per case it picks the fastest exact
method the rules allow:

  * usable items (weight <= W, value > 0) all fit  -> total value, O(n)
  * n <= 30                                        -> meet in the middle
  * n * W <= 2,000,000                             -> capacity DP
  * n * total value <= 2,000,000                   -> value DP

Both DPs are slice-vectorised list comprehensions; there is no
per-element Python loop over a DP table anywhere.
"""

import os
import sys
from bisect import bisect_right

LIMIT = 2_000_000


def meet_in_the_middle(items, W):
    """Exact solve for n <= 30 by enumerating both halves' subsets.

    Subsets are generated with the `pw += [x + w for x in pw]` pattern.
    The left half is sorted by weight and turned into a prefix-maximum of
    values, so each right-half subset needs one binary search.
    """
    half = len(items) // 2
    left_w = [0]
    left_v = [0]
    for w, v in items[:half]:
        left_w += [x + w for x in left_w]
        left_v += [x + v for x in left_v]
    right_w = [0]
    right_v = [0]
    for w, v in items[half:]:
        right_w += [x + w for x in right_w]
        right_v += [x + v for x in right_v]
    left = sorted((w, v) for w, v in zip(left_w, left_v) if w <= W)
    if not left:
        return 0
    weights = [w for w, _ in left]
    prefix = []
    top = 0
    for _, v in left:
        if v > top:
            top = v
        prefix.append(top)
    best = 0
    for w, v in zip(right_w, right_v):
        if w > W:
            continue
        i = bisect_right(weights, W - w) - 1
        if i >= 0:
            total = prefix[i] + v
            if total > best:
                best = total
    return best


def capacity_dp(items, W):
    """DP over capacities, vectorised with slice assignment.

    dp[c] = best value using capacity at most c. For each item the whole
    row update `dp[c] = max(dp[c], dp[c-w] + v)` runs as one list
    comprehension over zip(dp, dp[w:]), evaluated before the slice is
    written back, so every item is used at most once.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [b if b >= a + v else a + v for a, b in zip(dp, dp[w:])]
    return dp[W]


def value_dp(items, W, total_v):
    """DP over values, vectorised with slice assignment.

    dp[x] = smallest weight achieving total value exactly x (INF if
    unreachable). The answer is the largest x with dp[x] <= W.
    """
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w
                  for a, b in zip(dp[v:], dp[:total_v + 1 - v])]
    x = total_v
    while dp[x] > W:
        x -= 1
    return x


def solve(items, W):
    """Maximum total value of items (each once) with total weight <= W."""
    usable = [(w, v) for w, v in items if w <= W and v]
    n = len(usable)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    if n <= 30:
        return meet_in_the_middle(usable, W)
    if n * W <= LIMIT:
        return capacity_dp(usable, W)
    if n * total_v <= LIMIT:
        return value_dp(usable, W, total_v)
    # The rules guarantee one of the four bounds holds for every case;
    # this keeps the program total on input that violates them.
    return capacity_dp(usable, W) if W <= total_v else value_dp(usable, W, total_v)


def solve_file(in_path, out_path):
    with open(in_path, 'rb') as f:
        data = f.read().split()
    pos = 0
    t = int(data[pos])
    pos += 1
    out = []
    for _ in range(t):
        n = int(data[pos])
        w_cap = int(data[pos + 1])
        pos += 2
        nums = map(int, data[pos:pos + 2 * n])
        pos += 2 * n
        out.append(str(solve(list(zip(nums, nums)), w_cap)))
    directory = os.path.dirname(out_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(out_path, 'w') as f:
        f.write('\n'.join(out))
        f.write('\n')


def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return
    for name in sorted(os.listdir('/input')):
        if name.endswith('.in'):
            solve_file('/input/' + name, '/output/' + name[:-3] + '.out')


if __name__ == '__main__':
    main(sys.argv)
