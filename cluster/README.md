# Running the model steps on Blanca (`blanca-clearlab2`)

How to run step 4 (and later the translation steps) on CU Boulder's **Blanca**
cluster with `sinteractive`, using the **`blanca-clearlab2`** partition.

As in the earlier Qwen setup, everything that does not need a GPU (code,
environment, model download) is done first in a CPU-only session, because GPUs
on `blanca-clearlab2` may not be free right away.

**Flow:**
1. Login-node prep (no allocation)
2. CPU-only session: get the code, build the environment, download weights
3. GPU session: pilot run (10 instances), then the full run
4. Bring the results back

**Docs:** https://curc.readthedocs.io/en/latest/clusters/blanca/blanca.html

> **Do not reuse the old `qwen` environment.** It pins `transformers<4.38` for
> Qwen v1. Current models (Qwen3 and later, GLM, DeepSeek, Gemma, Llama) need a
> recent `transformers`, so this project uses its own environment, `fengshen`.

---

## Step 1 — Login-node prep (no GPU, no allocation)

```bash
ssh <your_identikey>@login.rc.colorado.edu
module load slurm/blanca              # every session (or put it in ~/.bashrc)
```

Check your access and the GPUs on the partition:

```bash
sinfo -p blanca-clearlab2 --Format=NodeList,Gres,GresUsed
sacctmgr show assoc user=$USER format=user,account,qos%60
```

Point the Hugging Face cache at group storage (weights are large; keep them off
the small home quota). Skip this if `~/.bashrc` already sets it from the
earlier project; the same cache can be shared.

```bash
export HF_HOME=/pl/active/<your_allocation>/hf_cache
mkdir -p $HF_HOME
echo 'export HF_HOME=/pl/active/<your_allocation>/hf_cache' >> ~/.bashrc
```

---

## Step 2 — CPU-only session: code, environment, weights

```bash
sinteractive --partition=blanca-clearlab2 --qos=blanca-clearlab2 \
  --ntasks=1 --cpus-per-task=4 --mem=32G --time=04:00:00
# if group nodes are busy:
# sinteractive --qos=preemptable --ntasks=1 --cpus-per-task=4 --mem=32G --time=04:00:00
```

### 2a. Get the code (private repo; `data/` is included)

```bash
cd /projects/$USER
git clone <your private repo URL> fengshen-cultural-mt
cd fengshen-cultural-mt
mkdir -p logs
```

If the compute node has no internet, run this `git clone` on the login node instead.

### 2b. Create the environment

```bash
module load anaconda
conda create -n fengshen python=3.11 -y
conda activate fengshen

# CUDA build of PyTorch (the wheel bundles its own CUDA runtime; installing
# works without a GPU). If torch.cuda.is_available() is False on the GPU node
# later, the node's driver is older than the wheel: reinstall from an older
# index, e.g. .../whl/cu118.
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install transformers accelerate huggingface_hub
```

### 2c. Pre-download the model weights

Compute nodes often have **no outbound internet**: a model that is not in
`$HF_HOME` fails with *"is not a local folder and is not a valid model
identifier"*. Download every model you will use now:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
# Explanation generator (not one of the evaluated models)
snapshot_download("<generator-model-id>")
# Evaluated models, for the later translation steps
# snapshot_download("<qwen-model-id>")
# snapshot_download("<gemma-model-id>")
# snapshot_download("<llama-model-id>")
PY
```

Llama and Gemma are **gated**: accept the licence on their Hugging Face page
first, then `huggingface-cli login` with a read token before downloading. Qwen,
GLM and DeepSeek repos are public: if a public download fails with
*"Repository Not Found ... Invalid username or password"*, a stale token is
being sent (see Troubleshooting).

Then release the CPU node: `exit`.

---

## Step 3 — GPU session: run step 4

```bash
sinteractive --partition=blanca-clearlab2 --qos=blanca-clearlab2 \
  --gres=gpu:1 --ntasks=1 --cpus-per-task=4 --mem=64G --time=04:00:00
```

GPU memory in bf16 is roughly **2 GB per billion parameters**, plus headroom.
Check the card with `nvidia-smi`; for models that do not fit, request
`--gres=gpu:2` (the script uses `device_map="auto"` and spreads the model).

```bash
module load anaconda      # torch wheels bundle CUDA; no cuda module needed to run
conda activate fengshen
cd /projects/$USER/fengshen-cultural-mt
export HF_HUB_OFFLINE=1   # use the cache only
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# pilot: 10 instances
python src/04_explanations.py --processed data/processed \
    --backend transformers --model <generator-model-id> --limit 10
```

Check `data/processed/explanations.xlsx`. If the explanations look fine, run
all instances (already generated ones are skipped):

```bash
python src/04_explanations.py --processed data/processed \
    --backend transformers --model <generator-model-id>
```

Add `--trust-remote-code` only for models whose Hub page says it is required.

**Batch alternative.** For long runs that should not depend on an open
terminal, submit `cluster/run_04.sbatch` instead:

```bash
sbatch cluster/run_04.sbatch <generator-model-id> --limit 10
squeue -u $USER
tail -f logs/fengshen-04-<jobid>.out
```

---

## Step 4 — Bring the results back

The outputs are `data/processed/explanations.xlsx` and
`data/processed/explanations_raw.jsonl`. From the **login node** (internet):

```bash
cd /projects/$USER/fengshen-cultural-mt
git add data/processed/explanations*
git commit -m "Step 4: draft explanations (<generator-model-id>)"
git push
```

Then `git pull` on your laptop and review the explanations in Excel.

---

## Reusing the setup next time

```bash
ssh <your_identikey>@login.rc.colorado.edu
module load slurm/blanca
sinteractive --partition=blanca-clearlab2 --qos=blanca-clearlab2 \
  --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=04:00:00
module load anaconda
conda activate fengshen
cd /projects/$USER/fengshen-cultural-mt
export HF_HUB_OFFLINE=1
```

---

## Troubleshooting

**GPU session pends.** Do Step 2 on a CPU node meanwhile; watch the queue with
`squeue -u $USER`. `--qos=preemptable` is an option (max 24 h, can be interrupted;
the script resumes where it stopped).

**`CUDA out of memory`.** Request `--gres=gpu:2`, a larger card, or a smaller
model.

**`... is not a local folder and is not a valid model identifier`.** The model
is not cached and the node cannot download it. Download it in a session with
internet (Step 2c); check that `$HF_HOME` is set the same way in both sessions.

**`Repository Not Found ... Invalid username or password` (public repo).** A
stale token is being sent:

```bash
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_TOKEN
huggingface-cli logout 2>/dev/null || true
rm -f "$HF_HOME/token" ~/.cache/huggingface/token
```

**Chat template / `enable_thinking` errors.** Upgrade `transformers`
(`pip install -U transformers`); the script falls back automatically when a
model's template does not accept `enable_thinking`.

**Modules missing after reconnect.** Re-run `module load slurm/blanca` and
`conda activate fengshen`.
