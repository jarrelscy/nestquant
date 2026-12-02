"""Download the public calibration sources (one shard each) to /data/Jarrel/ergo-nq/corpus/raw."""
from huggingface_hub import hf_hub_download
FILES = [
    ("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"),
    ("OpenAssistant/oasst2", "data/validation-00000-of-00001-1deeef95c3248fe0.parquet"),
    ("m-a-p/CodeFeedback-Filtered-Instruction", "CodeFeedback-Filtered-Instruction.jsonl"),
    ("codeparrot/github-code-clean", "data/train-00000-of-00880.parquet"),
    ("open-thoughts/OpenThoughts-114k", "data/train-00000-of-00006.parquet"),
    ("open-r1/OpenR1-Math-220k", "all/default-00000-of-00010.parquet"),
    ("nebius/SWE-agent-trajectories", "data/train-00000-of-00012.parquet"),
    ("SWE-Gym/OpenHands-Sampled-Trajectories", "data/train.raw-00000-of-00003.parquet"),
    ("NousResearch/hermes-function-calling-v1", "func-calling.json"),
    ("HuggingFaceFW/fineweb-edu", "data/CC-MAIN-2024-10/000_00000.parquet"),
]
for repo, f in FILES:
    try:
        p = hf_hub_download(repo, f, repo_type="dataset", local_dir=f"/data/Jarrel/ergo-nq/corpus/raw/{repo.replace('/', '__')}", token=False)
        print("ok", p, flush=True)
    except Exception as e:
        print("FAIL", repo, f, repr(e)[:200], flush=True)
