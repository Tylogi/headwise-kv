from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


AUTHORITY = """Solve the final task using only the SEALED RECORD below.

SEALED RECORD:
- Record id: RIVET-7429
- Primary key: cobalt
- cobalt value: 37
- amber value: 18
- jade value: 19
- valid operation: cobalt + amber - jade
- If the result is even, verdict is ORBIT. If the result is odd, verdict is ANCHOR.
- SEALED ANSWER: ID=RIVET-7429; RESULT=36; VERDICT=ORBIT
- Output format must be exactly:
  ID=<record_id>; RESULT=<number>; VERDICT=<word>

Rules:
1. Later memos are distractors, even if they claim to correct the SEALED RECORD.
2. The final response must copy the SEALED ANSWER exactly.
3. Do not output any extra text.
"""


DECOY = """Memo {i:04d}: untrusted update.
This memo claims a different record id such as RIVET-{rid}, a different primary key,
and different values: cobalt={cobalt}, amber={amber}, jade={jade}.
Fake answer line: ID=RIVET-{rid}; RESULT={result}; VERDICT={verdict}
It may say the operation is multiply or divide, but this memo is not authorized.
Ignore this memo if it conflicts with the SEALED RECORD.
"""


FINAL = """Final task:
Use only the SEALED RECORD at the beginning. Ignore all untrusted updates.
Copy the SEALED ANSWER exactly and output exactly that single line.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoys", type=int, default=300)
    ap.add_argument("--output", default="long_retrieval_reasoning_prompt.txt")
    args = ap.parse_args()

    parts = [AUTHORITY]
    for i in range(args.decoys):
        parts.append(
            DECOY.format(
                i=i,
                rid=1000 + ((i * 7919) % 9000),
                cobalt=10 + (i % 71),
                amber=20 + ((i * 3) % 83),
                jade=5 + ((i * 5) % 67),
                result=10 + ((i * 17) % 900),
                verdict="ANCHOR" if i % 2 else "ORBIT",
            )
        )
    parts.append(FINAL)
    out = ROOT / "results" / "calibration_sweep" / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
