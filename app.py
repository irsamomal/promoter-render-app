from itertools import product
import os
import joblib
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

app = Flask(__name__)

MODEL_PATH = "model.joblib"
POS_PATH = "positive_10pct.fasta"
NEG_PATH = "negative_10pct.fasta"
KMERS = ["".join(p) for p in product("ACGT", repeat=3)]

STATUS = {
    "trained": False,
    "total_samples": 0,
    "test_accuracy": None,
    "weights_file": MODEL_PATH,
    "weights_exists": False,
    "weights_size_bytes": 0,
}


def read_fasta_seqs(filepath):
    seqs = []
    buf = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if buf:
                    seqs.append("".join(buf).upper())
                    buf = []
            else:
                buf.append(line)
        if buf:
            seqs.append("".join(buf).upper())
    return seqs


def kmer_vec(seq, k=3):
    clean = "".join(c for c in seq.upper() if c in {"A", "C", "G", "T"})
    counts = {kmer: 0 for kmer in KMERS}
    total = max(len(clean) - k + 1, 1)
    for i in range(len(clean) - k + 1):
        sub = clean[i : i + k]
        if sub in counts:
            counts[sub] += 1
    return [counts[kmer] / total for kmer in KMERS]


def train_weights():
    pos_seqs = read_fasta_seqs(POS_PATH)
    neg_seqs = read_fasta_seqs(NEG_PATH)

    seqs = pos_seqs + neg_seqs
    labels = [1] * len(pos_seqs) + [0] * len(neg_seqs)

    X = np.array([kmer_vec(s) for s in seqs], dtype=np.float64)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    acc = float(accuracy_score(y_test, clf.predict(X_test)))
    joblib.dump(clf, MODEL_PATH)

    STATUS["trained"] = True
    STATUS["total_samples"] = len(seqs)
    STATUS["test_accuracy"] = round(acc, 4)
    STATUS["weights_exists"] = os.path.exists(MODEL_PATH)
    STATUS["weights_size_bytes"] = (
        os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0
    )
    return clf


def init_model():
    if os.path.exists(MODEL_PATH):
        clf = joblib.load(MODEL_PATH)
        pos_n = len(read_fasta_seqs(POS_PATH)) if os.path.exists(POS_PATH) else 0
        neg_n = len(read_fasta_seqs(NEG_PATH)) if os.path.exists(NEG_PATH) else 0
        STATUS["trained"] = True
        STATUS["total_samples"] = pos_n + neg_n
        STATUS["weights_exists"] = True
        STATUS["weights_size_bytes"] = os.path.getsize(MODEL_PATH)
        return clf
    return train_weights()


model = init_model()

PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Promoter Classifier (Flask + Render)</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 720px; margin: 36px auto; padding: 0 16px; }
    .box { border: 1px solid #ccc; border-radius: 8px; padding: 16px; margin-bottom: 18px; background: #f9f9f9; }
    textarea { width: 100%; height: 100px; font-family: monospace; padding: 8px; }
    button { padding: 9px 16px; font-size: 14px; margin-top: 10px; cursor: pointer; }
  </style>
</head>
<body>
  <h2>Promoter Sequence Classifier (10% Dataset)</h2>
  <div class="box">
    <h3>Model Weights Status</h3>
    <p><b>Trained:</b> {{ status.trained }} | <b>Samples:</b> {{ status.total_samples }} | <b>Accuracy:</b> {{ status.test_accuracy }}</p>
    <p><b>Weights File:</b> {{ status.weights_file }} (Exists: {{ status.weights_exists }}, Size: {{ status.weights_size_bytes }} bytes)</p>
    <form method="POST" action="/retrain">
      <button type="submit">Train Model on 10% DS & Save Weights</button>
    </form>
  </div>

  <form method="POST" action="/">
    <label><b>DNA Sequence (A, C, G, T):</b></label><br><br>
    <textarea name="sequence">{{ seq or '' }}</textarea><br>
    <button type="submit">Predict</button>
  </form>

  {% if res %}
  <div class="box" style="margin-top:16px; background:#fff;">
    <h3>Result: {{ res.label }}</h3>
    <p>Class: {{ res.prediction }} | Prob [0, 1]: {{ res.prob_0 }}, {{ res.prob_1 }}</p>
  </div>
  {% endif %}
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    global model
    res = None
    seq = ""
    if request.method == "POST":
        seq = request.form.get("sequence", "").strip()
        if seq:
            x = np.array([kmer_vec(seq)], dtype=np.float64)
            pred = int(model.predict(x)[0])
            probs = model.predict_proba(x)[0]
            res = {
                "prediction": pred,
                "label": "Positive Promoter (1)" if pred == 1 else "Negative (0)",
                "prob_0": round(float(probs[0]), 4),
                "prob_1": round(float(probs[1]), 4),
            }
    return render_template_string(PAGE, status=STATUS, res=res, seq=seq)


@app.route("/retrain", methods=["POST", "GET"])
def retrain():
    global model
    model = train_weights()
    return render_template_string(PAGE, status=STATUS, res=None, seq="")


@app.route("/status")
def status():
    return jsonify(STATUS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))