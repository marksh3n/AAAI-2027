# run CPU-heavy neusym simulations on Modal instead of the laptop: each job is one script with its arguments,
# run in its own container (2 cores); the JSON it writes comes back to the given local path.
#   modal run scripts/neusym_cpu_modal.py --jobs "h1_precision.py --design 0 --reps 40 => results/neusym/gc/h1_precision_0.json; ..."
import os, subprocess, sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("jax==0.10.2", "scipy==1.17.1", "numpy==2.4.6")
         .add_local_dir(f"{ROOT}/src/neusym", "/root/neusym"))
app = modal.App("neusym-cpu")


@app.function(image=image, cpu=2.0, memory=4096, timeout=3600)
def run(cmd: str) -> str:
    script, *args = cmd.split()
    subprocess.run([sys.executable, f"/root/neusym/{script}", *args, "--out", "/tmp/out.json"], check=True)
    return open("/tmp/out.json").read()


@app.local_entrypoint()
def main(jobs: str):
    pairs = [[x.strip() for x in j.split("=>")] for j in jobs.split(";") if j.strip()]
    for (cmd, out), text in zip(pairs, run.map([c for c, _ in pairs])):
        open(os.path.join(ROOT, out) if not os.path.isabs(out) else out, "w").write(text)
        print("wrote", out, flush=True)
