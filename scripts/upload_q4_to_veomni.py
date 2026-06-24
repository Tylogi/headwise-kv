#!/usr/bin/env python3
import argparse
import json
import os
import posixpath
import time
from pathlib import Path

import paramiko


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_ssh(client: paramiko.SSHClient, cmd: str, timeout: int = 600) -> tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    code = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    return code, out, err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="tylogi.heiyu.space")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--user", default="tylogi4090")
    parser.add_argument("--password-env", default="TYLOGI_SSH_PASS")
    parser.add_argument("--local-file", required=True)
    parser.add_argument("--remote-stage", default="/home/tylogi4090/Qwen3.6-27B-Q4_K_M.gguf.uploading")
    parser.add_argument("--container", default="veomni")
    parser.add_argument("--container-target", required=True)
    parser.add_argument("--progress-json", required=True)
    args = parser.parse_args()

    password = os.environ.get(args.password_env)
    if not password:
        raise RuntimeError(f"missing password env: {args.password_env}")

    local_file = Path(args.local_file)
    total = local_file.stat().st_size
    progress_path = Path(args.progress_json)
    started = time.time()
    last_write = 0.0
    last_bytes = 0

    def progress(done: int, total_bytes: int) -> None:
        nonlocal last_write, last_bytes
        now = time.time()
        if done == total_bytes or now - last_write >= 5:
            speed = (done - last_bytes) / max(now - last_write, 1e-6) if last_write else done / max(now - started, 1e-6)
            write_json(
                progress_path,
                {
                    "phase": "sftp_upload",
                    "done": done,
                    "total": total_bytes,
                    "percent": round(done * 100 / total_bytes, 3),
                    "speed_mib_s": round(speed / (1024 * 1024), 3),
                    "elapsed_s": round(now - started, 3),
                    "remote_stage": args.remote_stage,
                    "container_target": args.container_target,
                },
            )
            last_write = now
            last_bytes = done

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=args.host,
        port=args.port,
        username=args.user,
        password=password,
        look_for_keys=False,
        allow_agent=False,
        timeout=20,
        banner_timeout=20,
        auth_timeout=20,
    )
    sftp = client.open_sftp()
    write_json(progress_path, {"phase": "starting", "done": 0, "total": total})
    try:
        sftp.put(str(local_file), args.remote_stage, callback=progress)
    finally:
        sftp.close()

    code, out, err = run_ssh(client, f"stat -c '%s' {args.remote_stage!r}", timeout=60)
    if code != 0:
        raise RuntimeError(f"remote stat failed: {err or out}")
    remote_size = int(out.strip())
    if remote_size != total:
        raise RuntimeError(f"remote size mismatch: {remote_size} != {total}")

    target_dir = posixpath.dirname(args.container_target)
    copy_started = time.time()
    write_json(
        progress_path,
        {
            "phase": "docker_cp",
            "done": total,
            "total": total,
            "percent": 100.0,
            "elapsed_s": round(copy_started - started, 3),
            "remote_stage": args.remote_stage,
            "container_target": args.container_target,
        },
    )
    cmd = (
        f"docker exec {args.container} mkdir -p {target_dir!r} && "
        f"docker cp {args.remote_stage!r} {args.container}:{args.container_target!r} && "
        f"docker exec {args.container} stat -c '%s' {args.container_target!r}"
    )
    code, out, err = run_ssh(client, cmd, timeout=1800)
    if code != 0:
        raise RuntimeError(f"docker cp failed: {err or out}")
    container_size = int(out.strip().splitlines()[-1])
    if container_size != total:
        raise RuntimeError(f"container size mismatch: {container_size} != {total}")

    done_time = time.time()
    write_json(
        progress_path,
        {
            "phase": "complete",
            "done": total,
            "total": total,
            "percent": 100.0,
            "elapsed_s": round(done_time - started, 3),
            "docker_cp_s": round(done_time - copy_started, 3),
            "local_file": str(local_file),
            "remote_stage": args.remote_stage,
            "container_target": args.container_target,
            "container_size": container_size,
        },
    )
    client.close()


if __name__ == "__main__":
    main()
