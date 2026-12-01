"""Monitor and sync checkpoints from running Colab G4 Frontier Evo 2 20B Layer-19 SAE training."""
import os
import subprocess
import sys
from pathlib import Path

COLAB = "/Users/williamklett/.local/bin/colab"
SESSION = sys.argv[1] if len(sys.argv) > 1 else "evo2-20b-sae-b19"
LOCAL_OUT = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/step6_20b_sae_b19")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)


def colab_exec(code: str) -> str:
    r = subprocess.run(
        [COLAB, "--auth=adc", "exec", "-s", SESSION, "--timeout", "120"],
        input=code, text=True, capture_output=True, check=True,
    )
    return r.stdout


def main():
    check_code = r"""
import os, subprocess
pid = open('/content/sae_b19_train.pid').read().strip() if os.path.exists('/content/sae_b19_train.pid') else 'NONE'
alive = (subprocess.run(f'kill -0 {pid}', shell=True).returncode == 0) if pid.isdigit() else False
print(f'PID={pid} ALIVE={alive}')
out_dir = '/content/drive/MyDrive/evo2_20b_sae_b19' if os.path.isdir('/content/drive/MyDrive/evo2_20b_sae_b19') else '/content/sae_20b_b19_out'
print('OUT_DIR=' + out_dir)
import re
def _tok_key(name):
    m = re.search(r'_(\d+)M_infer\.pt$', name)
    return int(m.group(1)) if m else -1
ckpts = sorted([f for f in os.listdir(out_dir) if f.endswith('_infer.pt')], key=_tok_key) if os.path.exists(out_dir) else []
print('CKPTS=' + ','.join(ckpts))
if os.path.exists('/content/sae_b19_train.log'):
    lines = open('/content/sae_b19_train.log', errors='replace').readlines()
    print('--- TAIL ---')
    print(''.join(lines[-20:]))
"""
    out = colab_exec(check_code)
    print(out)

    remote_out = "/content/sae_20b_b19_out"
    for line in out.splitlines():
        if line.startswith("OUT_DIR="):
            remote_out = line.split("=", 1)[1].strip()

    # Download metrics (always fast, ~10 KB)
    subprocess.run(
        [COLAB, "--auth=adc", "download", "-s", SESSION, f"{remote_out}/train_metrics.jsonl", str(LOCAL_OUT / "train_metrics.jsonl")],
        check=False,
    )
    ckpts = []
    for line in out.splitlines():
        if line.startswith("CKPTS="):
            ckpts = [c for c in line.split("=", 1)[1].split(",") if c]
    done = ("=== TRAINING COMPLETE ===" in out) or ("ALIVE=False" in out)
    force_dl = ("--download-latest" in sys.argv)
    if ckpts and (done or force_dl):
        latest = ckpts[-1]
        dst = LOCAL_OUT / latest
        if not dst.exists():
            print(f"Downloading checkpoint {latest} -> {dst}...")
            subprocess.run(
                [COLAB, "--auth=adc", "download", "-s", SESSION, f"{remote_out}/{latest}", str(dst)],
                check=False,
            )


if __name__ == "__main__":
    main()
