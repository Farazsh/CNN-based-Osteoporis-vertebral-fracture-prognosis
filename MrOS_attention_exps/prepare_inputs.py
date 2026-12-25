"""Verify authorized MrOS inputs and build caches for attention experiments."""
import argparse
import csv
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "survival_outputs"
CLINICAL_FIELDS = (
    "GIAGE1 HWBMI XMMAXSQ FFHIP_EVER FFWST_EVER MHDIAB "
    "CARDIAC_ANY MUMEDOST TUDRPRWK TURSMOKE"
).split()
KEYS = ["Filename", "SubjectID", "Vertebra", "Dataset", "IF10SQ1", "TimeToFrax"]


def read_rows(path, delimiter=","):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def outcome(row):
    return int(row["Dataset"]), int(row["IF10SQ1"]), float(row["TimeToFrax"])


def validate(labels, patches, membership):
    extended = labels.with_name(labels.stem + "_baseline_extended.csv")
    original, clinical = read_rows(labels, ";"), read_rows(extended, ";")
    if len(original) != 7155 or len(clinical) != len(original):
        raise ValueError("Expected 7,155 rows in both ordered patch manifests.")
    if not set(CLINICAL_FIELDS).issubset(clinical[0]):
        raise ValueError("The extended labels lack required clinical columns.")
    people = {}
    seen = set()
    for raw, ext in zip(original, clinical, strict=True):
        if any(raw[key] != ext[key] for key in KEYS):
            raise ValueError("Base and extended label manifests differ in order or outcomes.")
        file = raw["Filename"]
        if file != f"{raw['SubjectID']}_{raw['Vertebra']}.nii.gz" or not (patches / file).is_file():
            raise ValueError("At least one listed patch is missing.")
        fold, event, time = outcome(raw)
        if time <= 0:
            continue
        key = raw["SubjectID"]
        pair = (key, raw["Vertebra"])
        if pair in seen or pair[1] not in {"L1", "L2"}:
            raise ValueError("Expected one patch per observed L1/L2 level.")
        seen.add(pair)
        record = (fold, event, time, *(ext[field] for field in CLINICAL_FIELDS))
        if people.setdefault(key, record) != record:
            raise ValueError("A participant has inconsistent outcome or clinical values.")
    ref = read_rows(membership)
    if len(ref) != len(people) or {row["SubjectID"] for row in ref} != people.keys():
        raise ValueError("Membership must have one row per eligible participant.")
    folds, events = Counter(), Counter()
    binary, binary_events = 0, 0
    for row in ref:
        key = row["SubjectID"]
        fold, event, time = outcome(row)
        if people[key][:3] != (fold, event, time) or row["cnn"] not in {"True", "False"}:
            raise ValueError("Historical binary membership requires matching outcomes and True/False flags.")
        folds[fold] += 1
        events[fold] += event
        binary += row["cnn"] == "True"
        binary_events += event and row["cnn"] == "True"
    if (dict(folds), dict(events), binary, binary_events) != (
        {0: 910, 1: 913, 2: 908, 3: 923}, {0: 22, 1: 23, 2: 23, 3: 24}, 2549, 92
    ):
        raise ValueError("Membership counts differ from the original study.")
    print("Validated 7,155 patch rows, 3,654 participants, 92 events and 2,549 binary participants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "patches", "membership", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.labels, args.patches, args.membership, args.checkpoint = (
        path.expanduser().resolve() for path in (args.labels, args.patches, args.membership, args.checkpoint)
    )
    if not args.checkpoint.is_file():
        parser.error("Supply the authorized pretrained BYOL checkpoint.")
    validate(args.labels, args.patches, args.membership)
    if args.check_only:
        return
    os.umask(0o077)
    for folder in ("figures_en", "attention_pilot", "attention_early", "attention_hpo", "cox_encoder"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    membership = OUT / "figures_en/oof.csv"
    if membership.exists() and membership.read_bytes() != args.membership.read_bytes():
        raise ValueError("The local membership already differs. Use a clean run directory.")
    if not membership.exists():
        shutil.copyfile(args.membership, membership)
    env = dict(os.environ, MROS_LABELS=str(args.labels), MROS_BYOL_CHECKPOINT=str(args.checkpoint))
    torch_python = os.environ.get("TORCH_PY", sys.executable)

    def run(script, *arguments, **overrides):
        subprocess.run(
            [torch_python, str(ROOT / script), *map(str, arguments)],
            cwd=ROOT, env=dict(env, **overrides), check=True
        )

    run("extract_vertebral_features.py", "--labels", args.labels, "--patches", args.patches,
        "--checkpoint", args.checkpoint)
    run("cox_cache.py")
    # Keep extraction serial across partitions to make cache preparation possible on one GPU.
    for script in ("pilot_extract.py", "hpo_extract3.py"):
        for part in range(4):
            run(script, part)


if __name__ == "__main__":
    main()
