# H1's bootstrap fanned out over Modal CPU containers: same draws, same fits, same output as
# `python src/neusym/h1.py ...` (the draws are generated here in order; each container fits a chunk of them).
# Full-data fits, the reading and the both-mixed fit run locally; only the bootstrap rounds run remotely.
#   modal run scripts/h1boot_modal.py --args "--e2 e2.jsonl --e2-out e2_out.jsonl --e3-out e3_out.jsonl
#       --e3c-out e3c_out.jsonl --peer-sources e13.jsonl --boot 2000 --out h1.json"
# measured Dec 13: 300 rounds in 8.4 min on 15 containers (~25 s per round on 2 cores, 20 rounds per container),
# reproducing the sequential run to 1e-6 (results/neusym/gc/h1_driver_test_modal300.json); 2,000 rounds ~ 10 min, ~$1.2-2
import os, shlex, sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("jax==0.10.2", "scipy==1.17.1", "numpy==2.4.6", "pandas")
         .add_local_dir(f"{ROOT}/src/neusym", "/root/neusym"))
app = modal.App("neusym-h1boot")


@app.function(image=image, cpu=2.0, memory=2048, timeout=3600, retries=1)
def chunk(job):
    sys.path.insert(0, "/root/neusym")
    import h1
    return h1.fit_chunk(job)


@app.local_entrypoint()
def main(args: str):
    sys.path.insert(0, f"{ROOT}/src/neusym")
    import h1
    h1.main(shlex.split(args), mapper=lambda jobs: chunk.map(jobs))
