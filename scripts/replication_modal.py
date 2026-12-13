# Modal wrapper for one model profile (E0_MODEL, src/replication/spec.py): sources, hidden states, the
# cohort cuts at spec.CUT and their re-runs, in app and Volume "e0-<model>". Same pattern as modal_app.py.
#   E0_MODEL=qwen3-1.7b modal run scripts/replication_modal.py --step smoke
#   then t0, sources --samples 6 --budget <$>, extract, cuts, bank --budget <$>, confidence
#   /vol/inputs   problems.jsonl (src/replication/dev_problems.py)
#   /vol/outputs  t0.jsonl, sources.jsonl, feats/, cuts.jsonl, bank.jsonl (+ .config.json / ledgers)
#   /vol/hf       HF_HOME
# every GPU step resumes: run_rollouts skips (prefix, round) rows already written.
import json, os, subprocess, sys, threading, time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
VOL = "/vol"
INP, OUT = f"{VOL}/inputs", f"{VOL}/outputs"
COMMIT_S = 120
DAY = 24 * 3600

# locally the repo's src/replication; inside the container the same files, mounted at /root/src
for p in (ROOT / "src" / "replication", Path("/root/src/replication")):
    if (p / "spec.py").exists():
        sys.path.insert(0, str(p))
        break
import spec  # noqa: E402

# E0_TAG keeps a second run of a model (e.g. -fresh, the confirmation problems) in its own app and Volume
NAME = f"e0-{spec.MODEL_KEY.replace('.', '-')}{os.environ.get('E0_TAG', '')}"

app = modal.App(NAME)
vol = modal.Volume.from_name(NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    # the pins are spec.VLLM_VERSION / spec.TRANSFORMERS_VERSION (per profile, spec.ENGINE); pandas / pyarrow
    # for feats.parquet
    .uv_pip_install(f"vllm=={spec.VLLM_VERSION}", f"transformers=={spec.TRANSFORMERS_VERSION}", "datasets",
                    "math-verify>=0.5", "pandas", "pyarrow", "scikit-learn", "joblib", "protobuf", "sentencepiece")
    .env({"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "E0_MODEL": spec.MODEL_KEY, "E0_POOL_TRUNC": os.environ.get("E0_POOL_TRUNC", ""), **spec.ENV})
    .add_local_dir(ROOT / "src", "/root/src", ignore=["**/__pycache__", "**/*.pyc"])
)
RUNNER = "/root/src/recovery/run_rollouts.py"
PREP = "/root/src/replication/gpu_prep.py"
CONF = "/root/src/replication/confidence.py"
SAMPLING = ["--temp", str(spec.TEMPERATURE), "--top-p", str(spec.TOP_P), "--revision", spec.MODEL_REVISION,
            "--model", spec.MODEL, "--dtype", spec.DTYPE, "--vllm-version", spec.VLLM_VERSION]
if spec.VLLM_ARGS:
    SAMPLING += ["--engine-args", json.dumps(spec.VLLM_ARGS, sort_keys=True)]


def _work(cmds):
    stop = threading.Event()

    def commit_loop():
        while not stop.wait(COMMIT_S):
            try:
                vol.commit()
            except Exception as e:
                print(f"[modal] volume commit failed: {e}", flush=True)

    os.makedirs(INP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    threading.Thread(target=commit_loop, daemon=True).start()
    try:
        for cmd in cmds:
            cmd = [sys.executable, *cmd]
            print("[modal] " + " ".join(cmd), flush=True)
            code = subprocess.call(cmd, cwd="/root")
            if code:
                raise RuntimeError(f"{' '.join(cmd[1:3])} exited with {code}")
    finally:
        stop.set()
        vol.commit()
        print("[modal] volume committed", flush=True)


common = dict(image=image, volumes={VOL: vol}, timeout=DAY)


@app.function(gpu="H100", **common)
def on_h100(cmds: list):
    _work(cmds)


@app.function(gpu="H200", **common)
def on_h200(cmds: list):
    _work(cmds)


@app.function(gpu="T4", **common)
def on_t4(cmds: list):
    _work(cmds)


@app.function(gpu="L4", **common)
def on_l4(cmds: list):
    _work(cmds)


@app.function(gpu="A10G", **common)
def on_a10g(cmds: list):
    _work(cmds)


@app.function(cpu=4, memory=16384, **common)
def on_cpu(cmds: list):
    _work(cmds)


CAPPED_S = 28 * 60


@app.function(gpu="H100", image=image, volumes={VOL: vol}, timeout=CAPPED_S)
def capped_h100(cmds):
    _work(cmds)


@app.function(gpu="H100", image=image, volumes={VOL: vol}, timeout=7200)
def readers_h100(cmds):
    _work(cmds)


@app.function(gpu="H100", image=image, volumes={VOL: vol}, timeout=3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def judge_h100(cmds):
    _work(cmds)


GPU_FNS = {"h100": on_h100, "h200": on_h200, "t4": on_t4, "l4": on_l4, "a10g": on_a10g}


def runner(prefix_file, out, rnd, n, ids, gpu, budget, key, extra=()):
    argv = [RUNNER, "--prefix-file", prefix_file, "--out", out, "--round", str(rnd), "--n", str(n),
            "--save-token-ids", ids, "--gpu", gpu, "--ledger-key", key, *SAMPLING, *extra]
    return argv + (["--budget-usd", str(budget)] if budget else [])


@app.local_entrypoint()
def main(step: str, gpu: str = "h100", budget: float = 0, samples: int = 0, smoke_gpu: str = "", seed: int = 0,
         prefixes: str = "", temp: float = 0, judge: str = "", problems: str = "problems.jsonl",
         capped: bool = False, mode: str = "", model: str = ""):
    """step: smoke | t0 | sources | extract | cuts | bank | status | confidence. samples: source traces per problem.
    smoke_gpu: run the smoke on this GPU instead of the T4 / L4 (e.g. h100 when no L4 is free).
    seed: base of the per-prefix seed stream for sources; a new draw on problems already sampled needs a new seed.
    prefixes: a run_rollouts prefix file in /inputs (src/neusym/prefixes.py), continued --samples times each into
    /outputs/<name>_out.jsonl; temp overrides the spec temperature.
    readers: --mode states|forced|prm over each comma-separated --prefixes file into /outputs/readers/<mode>_<file>
    (src/neusym/readers.py; --model for states/forced, --problems for prm; H100, two hours at most).
    capped: run the prefixes step on an H100 killed after 28 minutes (a hard cost cap for small runs; no budget).
    judge: HF id of a judge model; --prefixes is then a comma-separated list of prefix files in /inputs, scored by
    src/neusym/judge.py into /outputs/judge_<model>_<first prefix file>.jsonl (H100, one hour at most; HF_TOKEN from the local env)."""
    key = f"{step}-{gpu}-{time.strftime('%Y%m%d-%H%M%S')}"
    t0, src, cuts, bank, feats = (f"{OUT}/t0.jsonl", f"{OUT}/sources.jsonl", f"{OUT}/cuts.jsonl",
                                  f"{OUT}/bank.jsonl", f"{OUT}/feats")
    print(f"[e0] model {spec.MODEL} @ {spec.MODEL_REVISION[:8]}, app/volume {NAME}", flush=True)
    if step == "smoke":
        # the whole chain, small, on a T4 (an L4 for bf16 models): 2 bundled problems, 2 sources each capped
        # at 300 tokens, checkpoints 64 / 128, 2 re-runs per cut capped at 64; ends with gpu_prep
        # check --recompute
        s = f"{OUT}/smoke"
        cap = ["--max-tokens-cap"]
        sg = smoke_gpu or ("l4" if spec.DTYPE == "bfloat16" else "t4")
        if sg not in GPU_FNS:
            raise SystemExit(f"--smoke-gpu must be one of {', '.join(GPU_FNS)}")
        GPU_FNS[sg].remote([
            [PREP, "t0", "--problems", "/root/src/replication/smoke_problems.jsonl", "--out", f"{s}/t0.jsonl", "--smoke"],
            runner(f"{s}/t0.jsonl", f"{s}/sources.jsonl", 0, 2, "full", sg, 0, key, cap + ["300"]),
            [PREP, "extract", "--sources", f"{s}/sources.jsonl", "--t0", f"{s}/t0.jsonl", "--out", f"{s}/feats",
             "--checkpoints", "64,128", "--smoke"],
            [PREP, "cuts", "--sources", f"{s}/sources.jsonl", "--t0", f"{s}/t0.jsonl", "--out", f"{s}/cuts.jsonl",
             "--checkpoints", "64,128", "--smoke"],
            runner(f"{s}/cuts.jsonl", f"{s}/bank.jsonl", 0, 2, "sha", sg, 0, key, cap + ["64"]),
            [PREP, "check", "--sources", f"{s}/sources.jsonl", "--t0", f"{s}/t0.jsonl", "--feats", f"{s}/feats",
             "--bank", f"{s}/bank.jsonl", "--cuts", f"{s}/cuts.jsonl", "--smoke", "--recompute"],
        ])
        return
    if step == "t0":
        on_cpu.remote([[PREP, "t0", "--problems", f"{INP}/problems.jsonl", "--out", t0]])
    elif step == "sources":
        if not samples or not budget:
            raise SystemExit("--samples (source traces per problem) and --budget (Modal credit left, $) are required")
        GPU_FNS[gpu].remote([runner(t0, src, 0, samples, "full", gpu, budget, key, ["--seed", str(seed)])])
    elif step == "prefixes":
        if not (prefixes and samples and (budget or capped)):
            raise SystemExit("--prefixes (file in /inputs), --samples and --budget (or --capped) are required")
        extra = ["--seed", str(seed)] + (["--temp", str(temp)] if temp else [])
        out = f"{OUT}/{prefixes.rsplit('.', 1)[0]}_out.jsonl"
        fn = capped_h100 if capped else GPU_FNS[gpu]
        fn.remote([runner(f"{INP}/{prefixes}", out, 0, samples, "sha", "h100" if capped else gpu, budget, key, extra)])
    elif step == "readers":
        cmds = []
        for f in prefixes.split(","):
            out = f"{OUT}/readers/{mode}_{f.rsplit('.', 1)[0]}"
            extra = ["--model", model] if mode != "prm" else ["--problems", f"{INP}/{problems}"]
            cmds.append(["/root/src/neusym/readers.py", mode, "--prefixes", f"{INP}/{f}", "--out", out, *extra])
        readers_h100.remote(cmds)
    elif step == "judge":
        files = [f"{INP}/{f}" for f in prefixes.split(",")]
        out = f"{OUT}/judge_{judge.split('/')[-1]}_{prefixes.split(',')[0].rsplit('.', 1)[0]}.jsonl"
        judge_h100.remote([["/root/src/neusym/judge.py", "--prefixes", *files, "--problems", f"{INP}/{problems}",
                            "--judge", judge, "--out", out]])
    elif step == "extract":
        GPU_FNS[gpu].remote([[PREP, "extract", "--sources", src, "--t0", t0, "--out", feats]])
    elif step == "cuts":
        on_cpu.remote([[PREP, "cuts", "--sources", src, "--t0", t0, "--out", cuts]])
    elif step == "bank":
        if not budget:
            raise SystemExit("--budget is required (the Modal credit left, in $)")
        GPU_FNS[gpu].remote([runner(cuts, bank, 0, spec.K_PREFIX, "sha", gpu, budget, key)])
    elif step == "confidence":
        # per-token confidences of the bank's source prefixes (src/replication/confidence.py) -> /outputs/confidence.
        # Qwen3 / Ministral read their cuts file. DeepSeek's sources came from src/generate_vllm.py, so its
        # text is re-tokenized: /inputs/traces_B.jsonl and /inputs/ds_cohort.jsonl (re-run cuts with prefix_sha)
        out = f"{OUT}/confidence"
        cmd = ([CONF, "cuts", "--cuts", cuts, "--out", out] if spec.MODEL_KEY != "r1-1.5b" else
               [CONF, "ds", "--traces", f"{INP}/traces_B.jsonl", "--cohort", f"{INP}/ds_cohort.jsonl", "--out", out])
        GPU_FNS[gpu].remote([cmd])
    elif step == "status":
        on_cpu.remote([[RUNNER, "--prefix-file", t0, "--out", src, "--status"],
                       [RUNNER, "--prefix-file", cuts, "--out", bank, "--status"]])
    else:
        raise SystemExit(f"unknown step {step!r}")
