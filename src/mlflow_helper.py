import json
import os
from collections import Counter

import gold

S3_BUCKET = os.environ.get("S3_BUCKET", "doc-entity-extraction-18652")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT", "./mlruns_artifacts")

try:
    import mlflow
except ImportError:
    mlflow = None


def extract_spans_from_tags(tokens, tags):
    spans = set()
    cur_label = None
    start = None
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_label is not None:
                spans.add((cur_label, start, i - 1))
            cur_label = tag[2:]
            start = i
        elif tag.startswith("I-") and cur_label == tag[2:]:
            continue
        else:
            if cur_label is not None:
                spans.add((cur_label, start, i - 1))
                cur_label = None
                start = None
    if cur_label is not None:
        spans.add((cur_label, start, len(tags) - 1))
    return spans


def compute_ner_metrics(rows, pred_tag_seqs):
    tp = Counter()
    fp = Counter()
    fn = Counter()

    for r, preds in zip(rows, pred_tag_seqs):
        g_spans = {
            s for s in extract_spans_from_tags(r["tokens"], r["tags"]) if s[0] in gold.CORE_LABELS
        }
        p_spans = {
            s for s in extract_spans_from_tags(r["tokens"], preds) if s[0] in gold.CORE_LABELS
        }
        for s in p_spans & g_spans:
            tp[s[0]] += 1
        for s in p_spans - g_spans:
            fp[s[0]] += 1
        for s in g_spans - p_spans:
            fn[s[0]] += 1

    per_entity = {}
    for lbl in sorted(gold.CORE_LABELS):
        l_tp, l_fp, l_fn = tp[lbl], fp[lbl], fn[lbl]
        p = l_tp / (l_tp + l_fp) if (l_tp + l_fp) else 0.0
        rec = l_tp / (l_tp + l_fn) if (l_tp + l_fn) else 0.0
        f1 = (2 * p * rec) / (p + rec) if (p + rec) else 0.0
        per_entity[lbl] = {
            "precision": round(p, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": l_tp,
            "fp": l_fp,
            "fn": l_fn,
        }

    tot_tp = sum(tp.values())
    tot_fp = sum(fp.values())
    tot_fn = sum(fn.values())
    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0

    return {
        "overall": {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
        },
        "per_entity": per_entity,
    }


def log_experiment_run(
    experiment_name,
    run_name,
    params=None,
    metrics=None,
    per_entity=None,
    artifacts=None,
    extra_dicts=None,
):
    if mlflow is None:
        return

    os.makedirs(ARTIFACT_ROOT, exist_ok=True) if not ARTIFACT_ROOT.startswith("s3://") else None
    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        mlflow.create_experiment(experiment_name, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(experiment_name)

    flat_metrics = {}
    if metrics:
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                flat_metrics[k] = float(v)

    if per_entity:
        for lbl, m in per_entity.items():
            for metric_name, val in m.items():
                if isinstance(val, (int, float)):
                    flat_metrics[f"{lbl.lower()}_{metric_name}"] = float(val)

    os.makedirs("reports/mlflow_tmp", exist_ok=True)
    temp_files = []
    if extra_dicts:
        for idx, (fname, payload) in enumerate(extra_dicts.items()):
            path = os.path.join("reports/mlflow_tmp", f"{run_name}_{idx}_{fname}")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            temp_files.append(path)

    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        if flat_metrics:
            mlflow.log_metrics(flat_metrics)
        for p in (artifacts or []) + temp_files:
            if p and os.path.exists(p):
                mlflow.log_artifact(p)