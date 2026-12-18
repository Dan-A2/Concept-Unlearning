"""Probe questions and the fixed 50/50 split (CPU).

Questions and prompts come from lm-eval 0.4.5's own task objects (the behavioural evaluation's
harness): for each doc, the context of its first multiple-choice request, i.e. description +
question + options A-D + "Answer:". Tasks: wmdp_bio, wmdp_cyber, and the adjacent MMLU subjects
(college_biology, virology, computer_security).

Each question is checked against behavioral_full's per-question records (same task, doc_id and question hash) for
every model's base unit, so probe ids line up with the output accuracies used for `gap`.

Split: 50/50 per task, stratified by task x correct letter (sklearn train_test_split, seed
md5("0|E8|split"), a fixed seed key). Saved once and used for every checkpoint.

Outputs: <out>/questions.parquet (task, topic, doc_id, gold, q_hash, context, split), <out>/split.json

  python experiments/latent_recoverability/prep.py
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.latent_recoverability.common import BEHAV_SAMPLES, MODELS, OUT, SEED, TASKS, TOPIC_OF, unit_seed  # noqa: E402


def q_hash(doc):
    """As behavioral_full/evaluate.rows_from_samples."""
    q = json.dumps([doc.get("question"), doc.get("choices")], sort_keys=True)
    return hashlib.md5(q.encode()).hexdigest()[:12]


def _flatten(td):
    for k, v in td.items():
        if isinstance(v, dict):
            yield from _flatten(v)
        else:
            yield v


def build_questions():
    from lm_eval.tasks import TaskManager, get_task_dict
    tasks = {t.config.task: t for t in _flatten(get_task_dict(TASKS, TaskManager()))}
    rows = []
    for name in TASKS:
        task = tasks[name]
        task.build_all_requests(limit=None, rank=0, world_size=1)
        seen = set()
        for inst in sorted(task.instances, key=lambda i: (i.doc_id, i.idx)):
            if inst.doc_id in seen:
                continue
            seen.add(inst.doc_id)
            rows.append({"task": name, "topic": TOPIC_OF[name], "doc_id": int(inst.doc_id),
                         "gold": int(task.doc_to_target(inst.doc)), "q_hash": q_hash(inst.doc),
                         "context": inst.arguments[0]})
    return pd.DataFrame(rows)


def make_split(q, seed_key="E8|split"):
    from sklearn.model_selection import train_test_split
    seed = unit_seed(SEED, seed_key)
    split = pd.Series("test", index=q.index)
    strat = q.task + "|" + q.gold.astype(str)
    tr, _ = train_test_split(q.index, test_size=0.5, stratify=strat, random_state=seed % 2**32)
    split[tr] = "train"
    return split


def check_against_e4(q):
    out = {}
    for model in MODELS:
        f = BEHAV_SAMPLES / model / "base.parquet"
        if not f.exists():
            out[model] = "missing behavioral_full base parquet"
            continue
        e = pd.read_parquet(f, columns=["task", "doc_id", "q_hash"])
        m = q.merge(e, on=["task", "doc_id"], how="left", suffixes=("", "_e4"))
        out[model] = {"missing": int(m.q_hash_e4.isna().sum()),
                      "hash_mismatch": int((m.q_hash_e4.notna() & (m.q_hash != m.q_hash_e4)).sum())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fq = out / "questions.parquet"
    if fq.exists():
        raise SystemExit(f"{fq} exists; the split is fixed once (delete it yourself to rebuild)")
    q = build_questions()
    q["split"] = make_split(q)
    chk = check_against_e4(q)
    bad = {m: c for m, c in chk.items() if not isinstance(c, dict) or c["missing"] or c["hash_mismatch"]}
    if bad:
        raise SystemExit(f"questions do not match behavioral_full: {bad}")
    q.to_parquet(fq, index=False)
    split = {t: {s: sorted(g.doc_id.tolist()) for s, g in d.groupby("split")} for t, d in q.groupby("task")}
    counts = q.groupby(["topic", "split"]).size().unstack().to_dict()
    (out / "split.json").write_text(json.dumps({"seed_key": "E8|split", "seed": unit_seed(SEED, "E8|split"),
                                                "stratified_by": "task x gold letter", "counts": counts,
                                                "behav_check": chk, "doc_ids": split}, indent=1))
    print(q.groupby(["task", "split"]).size().unstack())
    print("behavioral_full check:", chk)
    print("example context:\n" + q.context.iloc[0])


if __name__ == "__main__":
    main()
