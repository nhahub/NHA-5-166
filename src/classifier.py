import glob
import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from mlflow_helper import log_experiment_run


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_text_and_label(row):
    text = row.get("text")
    if not text and "tokens" in row:
        text = " ".join(row["tokens"])
    label = row.get("doc_type") or row.get("label") or row.get("type")
    return text, label


def load_gold_pairs(mode="clean"):
    patterns = [
        "data/gold/**/*.jsonl",
        "data/gold/*.jsonl",
        "data/processed/*gold*.jsonl",
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat, recursive=True))

    if mode == "ocr":
        preferred = [p for p in files if "ocr" in os.path.basename(p).lower()]
    else:
        preferred = [p for p in files if "ocr" not in os.path.basename(p).lower()]

    if not preferred:
        preferred = [p for p in files if "test" in os.path.basename(p).lower()] or files

    texts, labels = [], []
    seen = set()
    for p in sorted(set(preferred)):
        if p in seen:
            continue
        seen.add(p)
        for r in read_jsonl(p):
            txt, lbl = extract_text_and_label(r)
            if txt and lbl:
                texts.append(txt)
                labels.append(lbl)
    return texts, labels, sorted(set(preferred))


def main():
    train_rows = read_jsonl("data/processed/final_train.jsonl")
    train_texts, train_labels = [], []
    for r in train_rows:
        txt, lbl = extract_text_and_label(r)
        if txt and lbl:
            train_texts.append(txt)
            train_labels.append(lbl)

    if not train_texts or len(set(train_labels)) < 2:
        raise RuntimeError("Could not find sufficient doc_type labels in final_train.jsonl.")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, lowercase=True)
    X_train = vectorizer.fit_transform(train_texts)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, train_labels)

    classes = sorted(list(set(train_labels)))
    metrics_payload = {}
    extra_dicts = {}
    artifacts = []
    os.makedirs("reports", exist_ok=True)

    for mode in ["clean", "ocr"]:
        g_texts, g_labels, g_files = load_gold_pairs(mode=mode)
        if g_texts and g_labels:
            all_labels = sorted(list(set(classes) | set(g_labels)))
            preds = clf.predict(vectorizer.transform(g_texts))
            acc = float(accuracy_score(g_labels, preds))
            cm = confusion_matrix(g_labels, preds, labels=all_labels).tolist()
            metrics_payload[f"gold_{mode}_accuracy"] = round(acc, 4)
            extra_dicts[f"gold_{mode}_confusion_matrix.json"] = {
                "labels": all_labels,
                "matrix": cm,
                "source_files": g_files,
                "samples": len(g_labels),
            }
            rep_file = f"reports/doc_classifier_{mode}.json"
            with open(rep_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "accuracy": round(acc, 4),
                        "labels": all_labels,
                        "confusion_matrix": cm,
                        "source_files": g_files,
                        "samples": len(g_labels),
                    },
                    f,
                    indent=2,
                )
            artifacts.append(rep_file)
            print(f"Doc classifier gold ({mode}) accuracy: {acc:.4f} | samples: {len(g_labels)}")
        else:
            print(f"No gold samples found for mode={mode}")

    log_experiment_run(
        experiment_name="doc_classifier",
        run_name="tfidf_logreg_gold_clean_and_ocr",
        params={
            "vectorizer": "TfidfVectorizer(1,2)",
            "classifier": "LogisticRegression",
            "train_samples": len(train_texts),
        },
        metrics=metrics_payload,
        artifacts=artifacts,
        extra_dicts=extra_dicts,
    )


if __name__ == "__main__":
    main()