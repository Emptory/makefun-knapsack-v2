#!/usr/bin/env python3
"""Random cross-validation of main.py against independent references.

Generates 200+ cases covering all four exact methods the rules allow
(everything fits, meet in the middle, capacity DP, value DP) plus
hand-made and random big-number edge cases. Small cases are checked
against a naive O(n*W) DP; big-number cases (n <= 15) against a subset
brute force. main.py is run end-to-end twice per batch via
`main.py <in> <out>` and every line is compared after ignoring trailing
whitespace and trailing blank lines.
"""

import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, 'main.py')

sys.path.insert(0, HERE)
import main as knapsack  # noqa: E402

# ----------------------------------------------------------------------
# Independent reference implementations
# ----------------------------------------------------------------------


def ref_dp(items, W):
    """Naive O(n*W) DP: obviously correct, slow."""
    dp = [0] * (W + 1)
    for w, v in items:
        if w <= W:
            for c in range(W, w - 1, -1):
                cand = dp[c - w] + v
                if cand > dp[c]:
                    dp[c] = cand
    return dp[W]


def ref_brute(items, W):
    """Brute force over all 2^n subsets (only usable for tiny n)."""
    n = len(items)
    best = 0
    for mask in range(1 << n):
        tw = 0
        tv = 0
        m = mask
        i = 0
        while m:
            if m & 1:
                tw += items[i][0]
                tv += items[i][1]
            m >>= 1
            i += 1
        if tw <= W and tv > best:
            best = tv
    return best


# ----------------------------------------------------------------------
# Branch coverage probe: which exact method does main.py pick?
# ----------------------------------------------------------------------

_calls = []


def _wrap(name):
    orig = getattr(knapsack, name)

    def rec(*args, **kwargs):
        _calls.append(name)
        return orig(*args, **kwargs)

    setattr(knapsack, name, rec)


for _name in ('meet_in_the_middle', 'capacity_dp', 'value_dp'):
    _wrap(_name)

FIT = 'fits'
MITM = 'meet_in_the_middle'
CAP = 'capacity_dp'
VAL = 'value_dp'


def probe(items, W):
    del _calls[:]
    knapsack.solve(items, W)
    return _calls[0] if _calls else FIT


# ----------------------------------------------------------------------
# Case generators, one per constraint kind
# ----------------------------------------------------------------------


def gen_fit(rng):
    """All usable items fit: answer is the usable total value."""
    n = rng.randint(0, 10)
    items = [(rng.randint(1, 40), rng.randint(0, 100)) for _ in range(n)]
    W = sum(w for w, _ in items) + rng.randint(0, 30)
    return items, W


def gen_mitm(rng):
    """n <= 30 and the usable items do not all fit."""
    n = rng.randint(1, 30)
    items = [(rng.randint(1, 40), rng.randint(0, 100)) for _ in range(n)]
    W = rng.randint(0, 60)
    return items, W


def gen_cap(rng):
    """n > 30, n*W <= 2e6, usable items do not all fit."""
    n = rng.randint(31, 60)
    W = rng.randint(1, 1000)
    items = [(rng.randint(20, 300), rng.randint(0, 50)) for _ in range(n)]
    return items, W


def gen_val(rng):
    """n > 30, n*W > 2e6, n*total_value <= 2e6: the value-DP kind."""
    n = rng.randint(31, 40)
    W = rng.randint(65_000, 75_000)
    items = [(rng.randint(2_500, 7_000), rng.randint(0, 9)) for _ in range(n)]
    return items, W


def gen_big(rng):
    """Big numbers (weight up to 1e12, value up to 1e9), tiny n."""
    n = rng.randint(1, 14)
    items = [(rng.randint(1, 10 ** 12), rng.randint(0, 10 ** 9))
             for _ in range(n)]
    W = rng.randint(0, 2 * 10 ** 18)
    return items, W


def gen_till(rng, kind, gen):
    for _ in range(500):
        items, W = gen(rng)
        if probe(items, W) == kind:
            return items, W
    raise RuntimeError('could not generate a %s case' % kind)


# Hand-made edge cases: (items, W, reference) with a brute-force ref.
EDGE_CASES = [
    ([], 0, 0),                                        # N=0, W=0
    ([], 10 ** 18, 0),                                # N=0, W>0
    ([(5, 7)], 0, 0),                                 # W=0 with items
    ([(3, 4)], 2, 0),                                 # every item too heavy
    ([(3, 4)], 3, 4),                                 # exact fit
    ([(2, 0), (3, 0), (1, 0)], 5, 0),                 # values of 0
    ([(4, 5), (4, 5), (4, 5), (4, 5)], 8, 10),        # four equal items
    ([(10, 100), (10, 1), (10, 1), (10, 1)], 20, 101),  # ratio-greedy loses
    ([(2, 1), (2, 1)], 2, 1),                         # "twice" would win
    ([(10 ** 12, 10 ** 9), (10 ** 12 - 1, 10 ** 9 - 1), (1, 0)],
     10 ** 18, 2 * 10 ** 9 - 1),                      # W=1e18, all fit
    ([(10 ** 12, 3), (10 ** 12, 2), (7 * 10 ** 11, 2),
      (8 * 10 ** 11, 1), (6 * 10 ** 11, 1)], 25 * 10 ** 11, 6),
    ([(10 ** 12, 10 ** 9), (999_999_999_999, 999_999_999)],
     10 ** 12, 10 ** 9),                              # 1e12 weights
]


def build_cases():
    rng = random.Random(20261211)
    cases = []          # (items, W, expected)
    plan = [(FIT, gen_fit, 60), (MITM, gen_mitm, 60), (CAP, gen_cap, 6),
            (VAL, gen_val, 4)]
    for kind, gen, count in plan:
        for _ in range(count):
            items, W = gen_till(rng, kind, gen)
            cases.append((items, W, ref_dp(items, W)))
    for _ in range(60):
        items, W = gen_big(rng)
        cases.append((items, W, ref_brute(items, W)))
    for items, W, expected in EDGE_CASES:
        # The hand-computed expectation is double-checked with the
        # independent brute force before being used.
        assert ref_brute(items, W) == expected, (items, W)
        cases.append((items, W, expected))
    return cases


def normalize(lines):
    """Drop trailing blank lines and trailing whitespace per line."""
    out = []
    for line in lines:
        stripped = line.rstrip()
        if stripped or out:
            out.append(stripped)
    while out and not out[-1]:
        out.pop()
    return out


def write_input(path, cases):
    with open(path, 'w') as f:
        f.write('%d\n' % len(cases))
        for items, W, _ in cases:
            f.write('%d %d\n' % (len(items), W))
            for w, v in items:
                f.write('%d %d\n' % (w, v))


def run_main(in_path, out_path):
    proc = subprocess.run([sys.executable, MAIN, in_path, out_path],
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError('main.py failed: %s' % proc.stderr.decode())


def main():
    cases = build_cases()
    print('generated %d cases' % len(cases))
    assert len(cases) >= 200, 'need at least 200 cases'
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, 'batch.in')
        write_input(in_path, cases)
        outs = []
        for run in range(2):  # the rules require two identical runs
            out_path = os.path.join(tmp, 'batch%d.out' % run)
            run_main(in_path, out_path)
            with open(out_path) as f:
                outs.append(normalize(f.read().splitlines()))
        if outs[0] != outs[1]:
            raise RuntimeError('two runs of main.py disagree')
        got = outs[0]
    if len(got) != len(cases):
        raise RuntimeError('expected %d lines, got %d'
                           % (len(cases), len(got)))
    failures = 0
    for i, ((items, W, expected), line) in enumerate(zip(cases, got)):
        if line != str(expected):
            failures += 1
            print('case %d WRONG: expected %s, got %s (n=%d, W=%d, items=%r)'
                  % (i, expected, line, len(items), W, items[:8]))
            if failures > 5:
                break
    if failures:
        raise SystemExit('FAIL: %d wrong answers' % failures)
    print('PASS: all %d cases correct (2 identical runs)' % len(cases))


if __name__ == '__main__':
    main()
