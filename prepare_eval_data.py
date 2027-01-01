#!/usr/bin/env python3
"""Build the frozen validation sets used by every ablation run.

cpt_val.jsonl  Turkish web text from the FineWeb-2 tur_Latn *test* split
               (pinned revision used by configs/recovery_continuation.yaml).
               Only the train split was ever a CPT input in this repo.
sft_val.jsonl  Held-out rows of the four approved SFT sources. The approved
               (trained) subset is regenerated with jamba-sft's own
               scripts/prepare_approved_sources.py logic and its SHA-256 must
               match approved_sources_manifest.json; held-out rows come after it
               in source order and are excluded when their normalized prompt
               occurs in the SFT mixture or matches a Gold prompt (exact or the
               mixture builder's fuzzy rule).

    python ablation/prepare_eval_data.py
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
# jamba-sft checkout, by default a sibling of the mamba-turkish-cptraining checkout (see README)
SFT_REPO = Path(os.environ.get("JAMBA_SFT_REPO", HERE.parent.parent / "jamba-sft"))
FINEWEB2 = {"repo": "HuggingFaceFW/fineweb-2", "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
            "file": "data/tur_Latn/test/000_00000.parquet"}
SFT_SOURCE_REVISIONS = {  # snapshots present in the HF cache used by the SFT data prep
    "AlicanKiraz0/Turkish-SFT-Dataset-v1.0": "5a5a852ab9067866d72ed92381205518feaae5fb",
    "TFLai/Turkish-Alpaca": "90f95895618a12d28ba99e9bff0c211920d488ec",
    "merve/turkish_instructions": "ed3381a23d9328b02054456d8ca5bdc157f617d5",
    "pthinc/turkish_instruct_dataset_micro": "b94e14b4e6ad5d65cf51c0b75c823cb4b9453dda",
}


def load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_cpt(out_dir: Path, n_docs: int, seed: int) -> dict:
    local = hf_hub_download(FINEWEB2["repo"], FINEWEB2["file"], repo_type="dataset", revision=FINEWEB2["revision"])
    table = pq.read_table(local, columns=["id", "text"])
    ids, texts = table.column("id").to_pylist(), table.column("text").to_pylist()
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    rows = []
    for i in order:
        if len(texts[i].strip()) >= 50:  # datasets.recovery.min_text_length
            rows.append({"id": ids[i], "text": texts[i]})
        if len(rows) == n_docs:
            break
    sha = write_jsonl(out_dir / "cpt_val.jsonl", rows)
    return {"source": FINEWEB2, "split_docs": len(texts), "docs": len(rows), "seed": seed, "sha256": sha}


def build_sft(out_dir: Path, per_source: int, seed: int) -> dict:
    prep = load_script(SFT_REPO / "scripts" / "prepare_approved_sources.py")
    mix = load_script(SFT_REPO / "scripts" / "build_sft_mixture.py")
    manifest = json.loads((SFT_REPO / "dataset/approved/approved_sources_manifest.json").read_text(encoding="utf-8"))
    expected_sha = {s["name"]: s["sha256"] for s in manifest["sources"]}

    mixture = [json.loads(line) for line in (SFT_REPO / "processed/final/mixture.jsonl").open(encoding="utf-8")]
    trained_prompts = {mix.norm(r["prompt"]) for r in mixture}
    gold = mix.gold_cases(SFT_REPO / "artifacts/gold/v1.jsonl")
    gold_prompts = {mix.norm(c["prompt"]) for c in gold}

    rows, report = [], {}
    for source in prep.SOURCES:
        local = Path(hf_hub_download(source["repo"], source["file"], repo_type="dataset",
                                     revision=SFT_SOURCE_REVISIONS[source["repo"]]))
        accepted, held_out, seen = [], [], set()
        dropped = {"in_mixture": 0, "gold": 0}
        for raw in prep.rows(local, source["kind"]):
            record = prep.normalize(raw, source["kind"])
            if not record:
                continue
            key = hashlib.sha256((record["prompt"].casefold().strip() + "\0" + record["answer"].casefold().strip()).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            record["source"] = source["name"]
            if len(accepted) < source["limit"]:  # exactly the rows prepare_approved_sources wrote
                accepted.append(record)
                continue
            p = mix.norm(record["prompt"])
            if p in trained_prompts:
                dropped["in_mixture"] += 1
            elif p in gold_prompts or any(mix.fuzzy_gold_match(record["prompt"], c["prompt"]) for c in gold):
                dropped["gold"] += 1
            else:
                held_out.append(record)
        approved_sha = hashlib.sha256("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted).encode()).hexdigest()
        if approved_sha != expected_sha[source["name"]]:
            raise RuntimeError(f"{source['name']}: regenerated approved subset does not match the SFT manifest")
        picked = random.Random(seed).sample(held_out, min(per_source, len(held_out)))
        rows.extend(picked)
        report[source["name"]] = {"revision": SFT_SOURCE_REVISIONS[source["repo"]], "approved_rows": len(accepted),
                                  "approved_sha256_verified": True, "held_out_candidates": len(held_out),
                                  "dropped": dropped, "sampled": len(picked)}
    sha = write_jsonl(out_dir / "sft_val.jsonl", rows)
    return {"sources": report, "rows": len(rows), "seed": seed, "sha256": sha,
            "excluded_against": {"mixture_rows": len(mixture), "gold_cases": len(gold)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(HERE / "data"))
    parser.add_argument("--cpt-docs", type=int, default=3000)
    parser.add_argument("--sft-per-source", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"cpt_val": build_cpt(out_dir, args.cpt_docs, args.seed),
                "sft_val": build_sft(out_dir, args.sft_per_source, args.seed)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
