# H1 coverage check (Amendment 6 item 3) on Modal CPUs: one container per simulated data set
#   modal run scripts/h1cov_modal.py --args "--lam2 0.5,0.72 --reps 100 --boot 200 --out results/neusym/gc/h1_coverage.json"
# ~23 CPU-s per fit (Dec 14 measurement); at the H1 bootstrap's measured ~$0.05-0.07 per core-hour:
# --lam2 0.5 (100 data sets x 201 fits, ~130 core-hours) ~ $6-9; adding 0.72 ~ $10-13
import os, shlex, sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("jax==0.10.2", "scipy==1.17.1", "numpy==2.4.6", "pandas")
         .add_local_dir(f"{ROOT}/src/neusym", "/root/neusym"))
app = modal.App("neusym-h1cov")


@app.function(image=image, cpu=2.0, memory=2048, timeout=7200, retries=1)
def one(job):
    sys.path.insert(0, "/root/neusym")
    import h1_coverage
    return h1_coverage.one(job)


@app.local_entrypoint()
def main(args: str):
    sys.path.insert(0, f"{ROOT}/src/neusym")
    import h1_coverage
    h1_coverage.main(shlex.split(args), mapper=lambda jobs: one.map(jobs, order_outputs=False))
