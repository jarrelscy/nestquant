"""T40 local decode traces: download the public prompt sources (benchmark / dataset prompts only) to
/data/Jarrel/ergo-nq/decode/prompts/raw/<repo>/...  (anonymous HF downloads, nothing is uploaded).

    /home/jarrelscy/.venv/bin/python fetch_prompts.py
"""
import sys
from huggingface_hub import hf_hub_download

OUT = "/data/Jarrel/ergo-nq/decode/prompts/raw"
FILES = [
    # train sources
    ("AI-MO/NuminaMath-CoT", "data/train-00001-of-00005.parquet"),
    ("openai/gsm8k", "main/train-00000-of-00001.parquet"),
    ("open-r1/codeforces", "data/train-00000-of-00011.parquet"),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl"),
    ("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"),
    ("HuggingFaceH4/ultrachat_200k", "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet"),
    ("HuggingFaceH4/no_robots", "data/train-00000-of-00001.parquet"),
    ("SWE-Gym/OpenHands-Sampled-Trajectories", "data/train.raw-00001-of-00003.parquet"),
    ("NousResearch/hermes-function-calling-v1", "glaive-function-calling-5k.json"),
    ("NousResearch/hermes-function-calling-v1", "func-calling-singleturn.json"),
    ("princeton-nlp/SWE-bench_Lite", "data/test-00000-of-00001.parquet"),
    # held-out sources (whole datasets, predictor validation only)
    ("HuggingFaceH4/MATH-500", "test.jsonl"),
    ("Maxwell-Jia/AIME_2024", "aime_2024_problems.parquet"),
    ("evalplus/humanevalplus", "test.jsonl"),
    ("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet"),
    ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
    ("lmarena-ai/arena-hard-auto", "data/arena-hard-v0.1/question.jsonl"),
    ("tatsu-lab/alpaca_eval", "alpaca_eval.json"),
    ("nebius/SWE-agent-trajectories", "data/train-00001-of-00012.parquet"),
    ("Team-ACE/ToolACE", "data.json"),
]
bad = 0
for repo, f in FILES:
    try:
        p = hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{OUT}/{repo.replace('/', '__')}", token=False)
        print("ok", p, flush=True)
    except Exception as e:      # noqa
        bad += 1
        print("FAIL", repo, f, repr(e)[:200], flush=True)
sys.exit(1 if bad else 0)
