import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import gold
from train_crf import read_jsonl, doc_to_features

TEST = "data/processed/final_test.jsonl"
MODEL = "models/crf_model.joblib"
OUT_PNG = "reports/confusion_matrix_crf_test.png"


def entity(tag):
    return tag[2:] if tag[:2] in ("B-", "I-") else "O"


def main():
    rows = read_jsonl(TEST)
    crf = joblib.load(MODEL)
    preds = crf.predict([doc_to_features(r) for r in rows])

    y_true = [entity(t) for r in rows for t in r["tags"]]
    y_pred = [entity(t) for seq in preds for t in seq]

    labels = sorted(gold.CORE_LABELS) + ["O"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title("CRF confusion matrix (test, token level)")

    threshold = cm.max() / 2
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print("Saved ->", OUT_PNG)


if __name__ == "__main__":
    main()