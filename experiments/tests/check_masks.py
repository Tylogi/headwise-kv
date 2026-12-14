"""Compile the CPU comparison tests against the current runtime's private mask helpers."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / "src_runtime/llama.cpp-9a532ae-kvmemfix"


def definition(source, signature):
    begin = source.index(signature)
    return source[begin : source.index("\n}", begin) + 2]


def mask_header():
    kv = (RUNTIME / "src/llama-kv-cache.cpp").read_text()
    graph = (RUNTIME / "src/llama-graph.cpp").read_text()
    begin = kv.index("struct args_set_input_kq_mask {")
    end = kv.index(
        "template<bool causal, bool swa, bool is_2d>\nstatic void set_input_kq_mask_impl", begin
    )
    descriptor = definition(kv, "void llama_kv_cache::set_input_kq_mask_window_positions(")
    # The CPU test owns the two cell arrays passed to the member function.
    descriptor = descriptor.replace(
        "void llama_kv_cache::set_input_kq_mask_window_positions(",
        "static void set_current_descriptor(const std::vector<llama_kv_cells> & v_cells, "
        "const std::vector<uint32_t> & seq_to_stream, ",
    ).replace(") const {", ") {")
    return "\n".join(
        [
            kv[begin:end],
            descriptor,
            definition(graph, "static bool tensor_has_buffer("),
            definition(graph, "static bool headwise_can_use_window_position_mask("),
            definition(
                graph,
                "template<typename Context>\nstatic std::unordered_map<ggml_tensor *, size_t> qwen35_last_head_mask_writers(",
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=RUNTIME / "build")
    args = parser.parse_args()
    lib = args.build.resolve() / "bin"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "mask-impl.h").write_text(mask_header())
        for test in ("dense", "dedup"):
            exe = path / test
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O2",
                    "-I",
                    path,
                    "-I",
                    RUNTIME / "src",
                    "-I",
                    RUNTIME / "include",
                    "-I",
                    RUNTIME / "ggml/include",
                    HERE / f"mask-{test}.cpp",
                    "-L",
                    lib,
                    f"-Wl,-rpath,{lib}",
                    "-lllama",
                    "-lggml",
                    "-lggml-cpu",
                    "-lggml-base",
                    "-o",
                    exe,
                ],
                check=True,
            )
            for enabled in ("0", "1") if test == "dedup" else ("1",):
                env = dict(os.environ, QWEN35_FAST_KQ_MASK="1", QWEN35_DEDUP_KQ_MASK=enabled)
                subprocess.run([exe], env=env, check=True)


if __name__ == "__main__":
    main()
