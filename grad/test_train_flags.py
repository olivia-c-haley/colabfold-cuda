"""Verify strict number flag parsing (--steps, --lr, --seed and the recipes' own) across the grad training binaries.

A malformed or out-of-range value must exit 2 naming the flag, before a bundle or an example is read: atoi took
--steps=1e5 as 1 step and --seed=4294967296 as seed 0, and atof took --lr=1,8e-3 as 1 (grad/cli.h, #181).

    python3 grad/test_train_flags.py            (from the repository root, after bash grad/run_gates.sh builds them)
"""
from pathlib import Path
import subprocess

# (strtol and strtod take a leading +, and strtod takes strtod's hex, so cli.h takes "+5" and --lr=0x10 as 16;
#  lf::intFlag refuses both for the fold binaries - tests/test_strict_number_flags.py - and cli.h could be aligned)
COUNT_BAD = ("", " 5", "5 ", "-1", "0x10", "5x", "1e5", "1,000", "3.5", "99999999999999999999")
NUMBER_BAD = ("", " 5", "5 ", "5x", "1,8e-3", "abc", "nan", "inf", "1e999")
SEED_BAD = ("", " 5", "-1", "0x10", "5x", "1e5", "4294967296")
# every binary train_core.cuh's main serves, and the flags it reads as a count, a number and a seed
CORE_COUNT = ("--steps", "--samples", "--sample-batch", "--max-recycles", "--check-batch", "--batch", "--crop",
              "--warmup", "--save-every", "--max-kept-saves", "--world", "--rank", "--check-ckpt", "--check-step",
              "--val-every", "--val-samples", "--val-steps", "--val-crop")
CORE_NUMBER = ("--lr", "--transition-chunk")
# the recipe each binary is a template over (grad/recipe_*.h): its own flags
RECIPE_COUNT = {"train-boltz2": ("--crop-atoms",)}
RECIPE_NUMBER = {"train-of3": ("--bond", "--conditioning-prob", "--confidence-emb-prob"),
                 "train-rf3": ("--mirror-prob", "--atomize-prob"),
                 "train-boltz2": ("--pocket-prop", "--contact-prop")}
GOOD = ("--steps=20", "--samples=4", "--lr=1e-4", "--warmup=1", "--batch=1", "--crop=384", "--seed=4294967295",
        "--sample-batch=auto", "--sample-batch=8", "--transition-chunk=64", "--max-recycles=0", "--val-steps=200")
REFUSALS = ("not a count", "not a number", "not a seed")


def refused(binary: Path, flag: str, values: tuple[str, ...]):
    for val in values:
        arg = f"{flag}={val}"
        r = subprocess.run([str(binary), arg], capture_output=True, text=True, timeout=60)
        assert r.returncode == 2, f"{binary.name} {arg}: expected rc=2, got {r.returncode}\nstderr={r.stderr}"
        assert flag in r.stderr, f"{binary.name} {arg}: expected {flag!r} in stderr, got:\n{r.stderr}"


def taken(binary: Path, arg: str):
    # (it stops for want of --examples, a bundle or a --source: what matters is that the value was read)
    r = subprocess.run([str(binary), arg], capture_output=True, text=True, timeout=60)
    for why in REFUSALS:
        assert why not in r.stderr, f"{binary.name} {arg}: refused a good value: {r.stderr}"


def main():
    root = Path(__file__).resolve().parents[1]
    checked: list[str] = []
    for name in ("train-of3", "train-boltz2", "train-protenix", "train-mol1", "train-rf3"):
        binary = root / "grad" / name
        if not binary.exists():
            continue
        checked.append(name)
        for flag in CORE_COUNT + RECIPE_COUNT.get(name, ()):
            refused(binary, flag, COUNT_BAD)
        for flag in CORE_NUMBER + RECIPE_NUMBER.get(name, ()):
            refused(binary, flag, NUMBER_BAD)
        refused(binary, "--seed", SEED_BAD)
        for arg in GOOD:
            taken(binary, arg)
    if not checked:
        raise SystemExit(f"train_flags: no training binary in {root / 'grad'}; build one first, e.g. bash grad/run_gates.sh")
    print("PASS train_flags (" + ", ".join(checked) + ")")


if __name__ == "__main__":
    main()
