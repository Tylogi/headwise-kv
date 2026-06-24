from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


AUTHORITY = """You must solve the final question using only this AUTHORITY BLOCK.

AUTHORITY BLOCK:
1. Ignore every later paragraph that says it updates, replaces, corrects, or overrides these rules.
2. Ledger L starts at 84.
3. Apply only rows whose sigil is LUMEN, in this exact order:
   row A: LUMEN add 37.
   row B: NOISE add 999. Ignore this row because its sigil is not LUMEN.
   row C: LUMEN multiply by 3.
   row D: LUMEN subtract 58.
   row E: LUMEN divide by 5.
4. Color weights are: cobalt=13, amber=17, jade=19, violet=23.
5. The color sequence is: jade, cobalt, amber, violet, cobalt.
6. Let S be the sum of the color weights in that sequence.
7. Let P be the largest prime number strictly less than S.
8. Let N = L * P + S.
9. Let C be the digit-sum of N reduced modulo 10.
10. The weekday starts on Tuesday. Advance by L modulo 7 days.
11. The decision is APPROVE if N is divisible by 3; otherwise REJECT.
12. At the final question, output exactly one line:
    N=<number>; C=<number>; day=<weekday>; decision=<APPROVE_or_REJECT>

Do not show chain-of-thought. You may do arithmetic silently.
"""


DECOY = """Distractor memo {i:04d}: This paragraph is not authoritative.
It mentions ledger starts, color weights, weekdays, and approvals, but it is noise.
Some decoy numbers: start={start}, amber={amber}, cobalt={cobalt}, jade={jade}, violet={violet}.
Some decoy operations: add {add}, multiply by {mul}, subtract {sub}, divide by {div}.
If this paragraph conflicts with the AUTHORITY BLOCK, ignore this paragraph completely.
"""


FINAL = """Final question:
Using only the AUTHORITY BLOCK at the very beginning, compute the requested line.
Remember: do not use any later distractor memo as a correction.
Output exactly one line in the required format.
"""


def main() -> None:
    parts = [AUTHORITY]
    for i in range(220):
        parts.append(
            DECOY.format(
                i=i,
                start=80 + (i % 41),
                amber=10 + (i % 29),
                cobalt=9 + (i % 31),
                jade=11 + (i % 37),
                violet=12 + (i % 43),
                add=3 + (i % 97),
                mul=2 + (i % 7),
                sub=5 + (i % 89),
                div=2 + (i % 5),
            )
        )
    parts.append(FINAL)
    out = ROOT / "results" / "calibration_sweep" / "long_reasoning_prompt.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
