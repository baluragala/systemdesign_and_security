"""Shared helper for explanation cells: print reasoning computed from the learner's own run."""


def say(*lines: str):
    """Print a 💡 explanation block. Every line is computed from real results, never hard-coded outcomes."""
    print("💡 " + lines[0])
    for ln in lines[1:]:
        print("   " + ln)


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"
