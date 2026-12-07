"""Write the five figure captions of report/figures.md as robust LaTeX macros \\capone ... \\capfive.

  python report/ieee/caps.py report/figures.md gen/caps.tex
"""
import re
import sys

from md2tex import inline

NAMES = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def main():
    caps = {}
    for line in open(sys.argv[1]):
        m = re.match(r"\*\*Figure (\d)\*\* \(`[^`]+`(?:; [^)]*)?\)\. (.*)", line.strip())
        if m:
            caps[int(m.group(1))] = inline(m.group(2))
    if sorted(caps) != [1, 2, 3, 4, 5]:
        raise SystemExit(f"captions found: {sorted(caps)}")
    with open(sys.argv[2], "w") as f:
        for k, v in sorted(caps.items()):
            f.write(f"\\DeclareRobustCommand{{\\cap{NAMES[k]}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
