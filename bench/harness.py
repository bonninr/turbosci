"""Runs whole programs with the original libraries and with the accelerators,
compares what they return, and shows where the time goes. Each engine runs its
rounds in a row, after one that does not count: both find their memory warm.
With --first the time is that of a single run in a process of its own.

    python bench/programs.py                  all programs
    python bench/programs.py NAME --profile   one, with its slowest calls
    python bench/programs.py --rounds 7 --first
"""
import argparse
import cProfile
import importlib
import math
import pstats
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np

PROGRAMS = {}


def program(prepare):
    """Marks a program; `prepare` makes its data, which is not timed."""

    def mark(run):
        PROGRAMS[run.__name__] = prepare, run
        return run

    return mark


def compare(a, b, path="result"):
    """0 where both are the same bit for bit, 1 within 1e-9, or an error."""
    if isinstance(a, dict):
        assert list(a) == list(b), path
        return max((compare(a[k], b[k], f"{path}.{k}") for k in a), default=0)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        return max((compare(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))), default=0)
    pd = sys.modules.get("pandas")
    if pd and isinstance(a, (pd.DataFrame, pd.Series, pd.Index)):
        kind = {pd.DataFrame: "frame", pd.Series: "series"}.get(type(a), "index")
        check = getattr(pd.testing, f"assert_{kind}_equal")
        try:
            check(a, b, check_exact=True)
            return 0
        except AssertionError:
            check(a, b, check_exact=False, rtol=1e-9, atol=1e-9)
            return 1
    if hasattr(a, "toarray"):
        return compare(a.toarray(), b.toarray(), path)
    x, y = np.asarray(a), np.asarray(b)
    assert x.dtype == y.dtype and x.shape == y.shape, f"{path}: {x.dtype} {x.shape}, {y.dtype} {y.shape}"
    if x.dtype == object:
        assert x.tolist() == y.tolist(), path
        return 0
    if x.tobytes() == y.tobytes():
        return 0
    assert x.dtype.kind in "fc" and np.allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True), path
    return 1


def main(engines):
    options = argparse.ArgumentParser()
    options.add_argument("names", nargs="*")
    options.add_argument("--with", dest="engines", default=engines)
    options.add_argument("--rounds", type=int, default=3)
    options.add_argument("--profile", action="store_true")
    options.add_argument("--first", action="store_true")
    options.add_argument("--alone", choices=("original", "faster"), help="for --first: one run, prints its time")
    options = options.parse_args()
    warnings.filterwarnings("ignore")
    modules = [importlib.import_module(name) for name in options.engines.split(",")]

    def turn(on):
        for module in modules if on else reversed(modules):
            (module.install if on else module.uninstall)()

    def clock(run, data):
        start = time.perf_counter()
        found = run(*data)
        return 1e3 * (time.perf_counter() - start), found

    if options.alone:
        prepare, run = PROGRAMS[options.names[0]]
        data = prepare()
        turn(options.alone == "faster")
        print(clock(run, data)[0])
        return

    def first(name, engine):
        call = [sys.executable, sys.argv[0], name, "--with", options.engines, "--alone", engine]
        return statistics.median(float(subprocess.run(call, capture_output=True, check=True, text=True).stdout) for _ in range(options.rounds))

    print(f"{'program':<22}{'original ms':>13}{'faster ms':>13}{'gain':>9}   results")
    gains = []
    for name in options.names or PROGRAMS:
        if options.first:
            plain, fast = first(name, "original"), first(name, "faster")
            gains.append(plain / fast)
            print(f"{name:<22}{plain:>13.1f}{fast:>13.1f}{plain / fast:>8.2f}x   first run", flush=True)
            continue
        prepare, run = PROGRAMS[name]
        data = prepare()
        times, state = {False: [], True: []}, 0
        for on in (False, True):
            turn(on)
            early = None
            for _ in range(options.rounds + 1):  # the first round warms up
                ms, found = clock(run, data)
                times[on].append(ms)
                early = early or [found]
            turn(False)
            if not on:
                want = found
                continue
            for result in (early[0], found):  # the original compares
                try:
                    state = max(state, compare(want, result))
                except AssertionError as error:
                    state = 2
                    print(f"  {name} DIFFERS: {str(error)[:300]}")
        plain, fast = (statistics.median(times[on][1:]) for on in (False, True))
        gains.append(plain / fast)
        print(f"{name:<22}{plain:>13.1f}{fast:>13.1f}{plain / fast:>8.2f}x   {('identical', 'within 1e-9', 'DIFFERENT')[state]}", flush=True)
        if options.profile:
            for on in (False, True):
                turn(on)
                watch = cProfile.Profile()
                watch.runcall(run, *data)
                turn(False)
                print(f"\n  {'with ' + options.engines if on else 'original'}, by own time:")
                for (file, line, call), (_, calls, own, whole, _) in sorted(pstats.Stats(watch).stats.items(), key=lambda s: -s[1][2])[:14]:
                    print(f"  {1e3 * own:>9.1f} ms {calls:>8} calls  {call[:60]}  {'/'.join(file.replace(chr(92), '/').split('/')[-2:])}:{line}")
            print()
    print(f"{'geometric mean':<48}{math.exp(statistics.mean(map(math.log, gains))):>8.2f}x   {sum(g >= 5 for g in gains)} of {len(gains)} at 5x or more")
