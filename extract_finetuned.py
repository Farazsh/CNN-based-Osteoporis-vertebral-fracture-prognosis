"""Extract a separate complete patch cache per outer fold."""
import argparse
import os
from pathlib import Path
import csv
import json
import torch
from extract_vertebral_features import DATA, LABELS, REPO_ROOT, extract, manifest, load_seresnet50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int, choices=range(4))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fold = args.fold
    base = Path(os.environ.get("MROS_BINARY_CHECKPOINT_DIR", DATA.parent / "data/checkpoints/MrOS_Prognostic_2026_NestedCV_outerloop"))
    path, = base.glob(f"20260331_*IF10SQ1*3468059_v2/Split{fold}/*.ckpt")
    split = LABELS.parent / LABELS.name.replace("clinical_censored_", "").replace("testsplit0", f"testsplit{fold}")
    with split.open() as f:
        train = {r["SubjectID"] for r in csv.DictReader(f, delimiter=";") if r["Split4"] == "Training"}
    with LABELS.open() as f:
        test = {r["SubjectID"] for r in csv.DictReader(f, delimiter=";") if int(r["Dataset"]) == fold}
    assert train and test and train.isdisjoint(test)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = load_seresnet50()
    weights = {k.removeprefix("backbone."): v for k,v in ck["state_dict"].items() if k.startswith("backbone.layer")}
    assert any(not torch.equal(p, weights[k]) for k,p in model.named_parameters())
    model.load_state_dict(weights, strict=True)
    args.patches = DATA / "patches_arbitary_sized"
    args.workers, args.batch_size = 4, 32
    names, _ = manifest(LABELS, args.patches)
    dest = REPO_ROOT / "survival_outputs/rsf_finetuned_3468059" / f"fold{fold}"
    dest.mkdir(parents=True, exist_ok=True)
    config = dest / "extraction_config.json"
    config.unlink(missing_ok=True)
    extract(model.to(args.device).eval(), names, args, dest)
    config.write_text(json.dumps(dict(labels=str(LABELS), checkpoint=str(path), split=str(split),
                                      fold=fold, size=47, steps=ck["global_step"], train_subjects=len(train)), indent=2))


if __name__ == "__main__":
    main()
