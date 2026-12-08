"""Uploads a merged checkpoint from the maru-runs volume to a private Hugging Face model repo, from a Modal CPU
container, so the weights never pass through the machine that launches it (HF_TOKEN comes from maru-secrets):

    modal run modal_app/publish.py --checkpoint arm-w-f1/checkpoint-40 --repo-id Rayyer220/maru-20b \
        --card-file <README.md>

Only what serving needs goes up: the configs, the safetensors shards and their index, the tokenizer and the chat
template; the LoRA resume adapter goes under ``adapter/`` when it is smaller than ``--adapter-limit-gb``. The repo is
created private, and an existing repo that is public is refused before anything is sent.
"""

import json
import sys
import time
from pathlib import Path

import modal

RUNS = "/runs"
SERVING_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "training_provenance.json")

# Pinned: huggingface_hub 2.6 has no HfApi.upload_large_folder.
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]==1.12.0")
runs_volume = modal.Volume.from_name("maru-runs", version=2)
app = modal.App("maru-publish", image=image, secrets=[modal.Secret.from_name("maru-secrets")])


@app.function(volumes={RUNS: runs_volume.read_only()}, cpu=8.0, memory=16384, timeout=4 * 3600)
def publish_job(checkpoint: str, repo_id: str, card: str, adapter_limit_gb: float) -> dict:
    """Stages links to the files to upload in local scratch (upload_large_folder keeps its resume state beside them,
    never in the read-only checkpoint), uploads them with the card and returns the repo's files and sizes."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - in the container image only

    started = time.monotonic()
    source = Path(RUNS, checkpoint)
    shards = sorted(path.name for path in source.glob("model-*.safetensors"))
    index = json.loads((source / "model.safetensors.index.json").read_text())
    if sorted(set(index["weight_map"].values())) != shards:
        raise RuntimeError(f"{source}: the index names other shards than the {len(shards)} on disk")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="model").private:
        raise RuntimeError(f"{repo_id} is public; this job uploads only to a private repo")

    stage = Path("/tmp/stage")
    stage.mkdir()
    for name in (*SERVING_FILES, *shards):
        if (source / name).is_file():
            (stage / name).symlink_to(source / name)
    adapter_dir = source / "resume_adapter"
    adapter_bytes = sum(
        (adapter_dir / name).stat().st_size for name in ADAPTER_FILES if (adapter_dir / name).is_file()
    )
    adapter = adapter_dir.is_dir() and adapter_bytes < adapter_limit_gb * 1e9
    if adapter:
        (stage / "adapter").mkdir()
        for name in ADAPTER_FILES:
            if (adapter_dir / name).is_file():
                (stage / "adapter" / name).symlink_to(adapter_dir / name)
    (stage / "README.md").write_text(card, encoding="utf-8")

    api.upload_large_folder(repo_id=repo_id, folder_path=stage, repo_type="model", num_workers=8)
    files = {
        entry.path: entry.size
        for entry in api.list_repo_tree(repo_id, repo_type="model", recursive=True)
        if getattr(entry, "size", None) is not None
    }
    return {
        "repo_id": repo_id,
        "private": api.repo_info(repo_id, repo_type="model").private,
        "adapter": "uploaded" if adapter else f"skipped ({adapter_bytes / 1e9:.2f} GB)",
        "files": files,
        "total_gb": round(sum(files.values()) / 1e9, 2),
        "elapsed_s": round(time.monotonic() - started, 1),
    }


@app.local_entrypoint()
def main(checkpoint: str, repo_id: str, card_file: str, adapter_limit_gb: float = 3.0):
    card = Path(card_file).read_text(encoding="utf-8")
    result = publish_job.remote(checkpoint, repo_id, card, adapter_limit_gb)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
