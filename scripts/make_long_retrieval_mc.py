from __future__ import annotations

import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def put_string(buf: bytearray, text: str) -> None:
    data = text.encode("utf-8")
    buf.extend(struct.pack("<I", len(data)))
    buf.extend(data)


def put_answers(buf: bytearray, answers: list[str], labels: list[int]) -> None:
    buf.extend(struct.pack("<I", len(answers)))
    for answer in answers:
        put_string(buf, answer)
    buf.extend(struct.pack("<" + "i" * len(labels), *labels))


def main() -> None:
    prompt = (ROOT / "results" / "calibration_sweep" / "long_retrieval_reasoning_prompt.txt").read_text(encoding="utf-8")
    question = prompt + "\nAnswer:"
    answers = [
        "ID=RIVET-7429; RESULT=36; VERDICT=ORBIT",
        "ID=RIVET-6081; RESULT=860; VERDICT=ANCHOR",
    ]
    labels = [1, 0]

    def make_task() -> bytes:
        body = bytearray()
        put_string(body, question)
        put_answers(body, answers, labels)
        put_answers(body, [], [])
        return bytes(body)

    tasks = [make_task(), make_task()]
    header = bytearray()
    header.extend(struct.pack("<I", len(tasks)))
    pos = 4 + 4 * len(tasks)
    for task in tasks:
        header.extend(struct.pack("<I", pos))
        pos += len(task)

    out = ROOT / "results" / "calibration_sweep" / "long_retrieval_mc.bin"
    out.write_bytes(bytes(header + b"".join(tasks)))
    print(out)


if __name__ == "__main__":
    main()
