"""Prepare offline-ready real LLM and natural image assets inside v2/."""
import os
import sys
import json
import torch
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_CACHE = os.path.join(ROOT, "cache", "hf")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(HF_CACHE, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from transformers import AutoTokenizer, AutoModelForCausalLM

def download_llm():
    candidates = ["Qwen/Qwen2.5-0.5B-Instruct", "facebook/opt-350m", "gpt2"]
    endpoints = [None, "https://hf-mirror.com"]
    for endpoint in endpoints:
        if endpoint:
            os.environ["HF_ENDPOINT"] = endpoint
        else:
            os.environ.pop("HF_ENDPOINT", None)
        for repo in candidates:
            try:
                print(f"[LLM] Trying {repo} via {endpoint or 'default'}...", flush=True)
                tok = AutoTokenizer.from_pretrained(repo, cache_dir=HF_CACHE)
                mdl = AutoModelForCausalLM.from_pretrained(
                    repo, cache_dir=HF_CACHE, torch_dtype=torch.float16
                )
                del mdl
                print(f"[LLM] Downloaded & cached: {repo}", flush=True)
                return repo, endpoint or "default"
            except Exception as e:
                print(f"[LLM] Failed {repo} ({endpoint or 'default'}): {e}", flush=True)
    raise RuntimeError("All LLM candidates failed to download.")

def download_images():
    try:
        print("[IMG] Trying Flowers102 (test split)...", flush=True)
        ds = torchvision.datasets.Flowers102(root=DATA_DIR, split="test", download=True)
        print(f"[IMG] Flowers102 test count: {len(ds)}", flush=True)
        return "Flowers102_test", len(ds)
    except Exception as e:
        print(f"[IMG] Flowers102 failed: {e}; falling back to CIFAR10...", flush=True)
        ds = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True)
        print(f"[IMG] CIFAR10 test count: {len(ds)}", flush=True)
        return "CIFAR10_test", len(ds)

def verify_offline(repo):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=HF_CACHE, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        repo, cache_dir=HF_CACHE, local_files_only=True, torch_dtype=torch.float16
    ).to("cuda")
    inp = tok("Artificial intelligence governance requires", return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = mdl(**inp)
    print(f"[OFFLINE CHECK] CUDA forward ok, logits shape={tuple(out.logits.shape)}", flush=True)

if __name__ == "__main__":
    repo, src = download_llm()
    img_name, img_count = download_images()
    verify_offline(repo)
    meta = {
        "llm_repo": repo,
        "hf_endpoint": src,
        "hf_cache": HF_CACHE,
        "image_dataset": img_name,
        "image_count": img_count,
        "data_dir": DATA_DIR,
    }
    with open(os.path.join(ROOT, "outputs", "assets_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("[DONE] Manifest saved.", flush=True)
