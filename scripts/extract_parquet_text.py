from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--column", default="text")
    ap.add_argument("--max-bytes", type=int, default=20_000_000)
    args = ap.parse_args()

    pf = pq.ParquetFile(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    rows = 0
    chosen_column = args.column
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for batch in pf.iter_batches(batch_size=2048):
            cols = batch.schema.names
            if chosen_column not in cols:
                chosen_column = cols[0]
            arr = batch.column(cols.index(chosen_column)).to_pylist()
            for text in arr:
                if not text:
                    continue
                s = str(text).replace("\x00", " ")
                f.write(s)
                f.write("\n\n")
                written += len(s.encode("utf-8", errors="ignore")) + 2
                rows += 1
                if written >= args.max_bytes:
                    print(json.dumps({"output": str(args.output), "rows": rows, "bytes": args.output.stat().st_size, "column": chosen_column}))
                    return

    print(json.dumps({"output": str(args.output), "rows": rows, "bytes": args.output.stat().st_size, "column": chosen_column}))


if __name__ == "__main__":
    main()

