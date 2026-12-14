"""Run all six methods and trace a tiny four-block Qwen model on the CPU."""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
import systems
from calibration import sampled

sys.path.insert(0, str(runtime.RUNTIME / "gguf-py"))
import gguf


def make_model(work):
    # Three recurrent blocks and one attention block use a 64-wide residual stream.
    # The name selects the 9B grouped-mask path. All weights are synthetic.
    rng = np.random.default_rng(0)
    g = gguf.GGUFWriter(work / "test.gguf", "qwen35")
    g.add_name("Qwen3.5-9B")
    for f, v in dict(
        context_length=8192,
        embedding_length=64,
        block_count=4,
        feed_forward_length=128,
        head_count=16,
        head_count_kv=4,
        layer_norm_rms_eps=1e-6,
        full_attention_interval=4,
        key_length=256,
        value_length=256,
        rope_dimension_count=64,
        rope_dimension_sections=[11, 11, 10, 0],
        rope_freq_base=10000000.0,
        ssm_conv_kernel=4,
        ssm_inner_size=128,
        ssm_state_size=32,
        ssm_time_step_rank=4,
        ssm_group_count=2,
    ).items():
        getattr(g, "add_" + f)(v)
    vocab = (
        ["<unk>", "<s>", "</s>"]
        + [f"<0x{i:02X}>" for i in range(256)]
        + ["▁", "h", "e", "l", "o", "▁h", "▁he", "▁hel", "▁hell", "▁hello"]
    )
    g.add_tokenizer_model("llama")
    g.add_token_list(vocab)
    g.add_token_types([2, 3, 3] + [6] * 256 + [1] * 10)
    g.add_token_scores([0.0] * 264 + [1.0, 2.0, 3.0, 4.0, 5.0])
    g.add_unk_token_id(0)
    g.add_bos_token_id(1)
    g.add_eos_token_id(2)
    g.add_add_bos_token(False)
    g.add_add_space_prefix(False)

    def write(name, *shape):
        t = (
            np.ones(shape, dtype=np.float32)
            if len(shape) == 1
            else (rng.standard_normal(shape) * 0.01).astype(np.float32)
        )
        if name.endswith("ssm_a"):
            t *= -1
        g.add_tensor(name, t)

    write("token_embd.weight", len(vocab), 64)
    write("output_norm.weight", 64)
    for l in range(4):
        tensors = {
            "attn_norm.weight": (64,),
            "post_attention_norm.weight": (64,),
            "ffn_gate.weight": (128, 64),
            "ffn_down.weight": (64, 128),
            "ffn_up.weight": (128, 64),
        }
        if l == 3:
            tensors.update(
                {
                    "attn_q.weight": (8192, 64),
                    "attn_k.weight": (1024, 64),
                    "attn_v.weight": (1024, 64),
                    "attn_output.weight": (64, 4096),
                    "attn_q_norm.weight": (256,),
                    "attn_k_norm.weight": (256,),
                }
            )
        else:
            tensors.update(
                {
                    "attn_qkv.weight": (256, 64),
                    "attn_gate.weight": (128, 64),
                    "ssm_conv1d.weight": (256, 4),
                    "ssm_dt.bias": (4,),
                    "ssm_a": (4,),
                    "ssm_beta.weight": (4, 64),
                    "ssm_alpha.weight": (4, 64),
                    "ssm_norm.weight": (32,),
                    "ssm_out.weight": (64, 128),
                }
            )
        for name, shape in tensors.items():
            write(f"blk.{l}.{name}", *shape)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    (work / "hello.txt").write_text(" hello" * 3000)


def check_method(work, build, method):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ctx = 1024
    env = runtime.settings("9b", method, ctx, "systems", work)
    if method == "headwise":
        env["QWEN35_PER_KV_WINDOWS_BY_LAYER"] = "3:256,512,0,256"
    if method in runtime.DYNAMIC + runtime.FIXED:
        env["QWEN35_KV_BASELINE_LAYERS"] = "3"
    if method in runtime.DYNAMIC:
        env["QWEN35_KV_BASE_CAPACITY"] = "512"
    if method == "headkv_r2":
        scores = work / "scores.json"
        scores.write_text(json.dumps([0.0] * 48 + [1.0] * 16))
        env.update(QWEN35_HEADKV_SCORES_FILE=str(scores), QWEN35_HEADKV_BASE_CAPACITY="128")
    if method == "duoattention":
        path = work / "duo.json"
        role = json.loads(path.read_text())
        role.update(n_layers=4, retrieval_heads={"3": list(range(8))})
        path.write_text(json.dumps(role))
    cmd = runtime.command(build / "bin/llama-server", work / "test.gguf", ctx, port)
    for flag, value in {"-t": 2, "-tb": 2, "-ngl": 0, "-b": 256, "-ub": 128}.items():
        cmd[cmd.index(flag) + 1] = str(value)
    log = work / f"{method}.log"
    url = f"http://127.0.0.1:{port}"
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, env=runtime.environment(env), stdout=f, stderr=f)
        try:
            systems.wait_ready(proc, url, ctx)
            timing, tokens = systems.completion(url, ctx - 129)
        except Exception:
            print(log.read_text(errors="replace")[-1800:], file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    systems.check_activation(method, log.read_text(errors="replace"))
    print(f"{method} evaluated {timing['prompt_tokens']} prompt tokens and generated {len(tokens)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=runtime.RUNTIME / "build")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        make_model(work)
        for method in runtime.METHODS:
            check_method(work, args.build, method)
        trace = argparse.Namespace(
            out_dir=work,
            gdn_binary=args.build / "bin/llama-gdn-trace",
            model=work / "test.gguf",
            text=work / "hello.txt",
            ctx=256,
            batch=128,
            ubatch=32,
            ngl=0,
            arm="seqcalib",
            tau=0.995,
        )
        result = sampled.calibrate_layer(
            trace, 3, {3: [0] * 4}, [5, 15, 32, 65, 127, 128, 152, 180, 205, 250], [32, 64, 128], 4
        )
        if result["n_q_heads"] != 16 or len(result["chosen_windows"]) != 4:
            raise ValueError("wrong trace geometry")
        print("Verified sampled output across two batches and eight microbatches")


if __name__ == "__main__":
    main()
