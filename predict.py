"""Score new URLs (character CNN) or HDFS log sequences (LSTM).

Usage:  python predict.py input.csv output.csv

The input CSV needs a column `url`, or a column `events` ("E5 E22 E5 E11" or "[E5,E22,E5,E11]").
The output has the same rows plus `score` (0-1, higher = more suspicious) and `alert`
(1 if score >= the threshold chosen on validation). URLs are treated as strings and never opened.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):
    def __init__(self, V, emb=32, filters=128, kernel=5, p=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(filters, 1)

    def forward(self, x, n=None):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.out(self.drop(h.max(dim=2).values)).squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, E, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(E, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, n):
        packed = pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.out(h[-1]).squeeze(1)


def load(kind):
    """Return (model, checkpoint) for kind = 'url' or 'events'."""
    if kind == "url":
        ck = torch.load(MODELS / "char_cnn.pt", weights_only=True)
        model = CharCNN(ck["V"])
    else:
        ck = torch.load(MODELS / "log_lstm.pt", weights_only=True)
        model = LogLSTM(ck["E"])
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def score(kind, texts, model, ck, bs=2048):
    """texts: iterable of strings. Returns a float64 array of scores."""
    tokens = [list(t.strip()) if kind == "url" else re.findall(r"E\d+", t) for t in texts]
    X = np.zeros((len(tokens), ck["L"]), dtype=np.int64)
    n = np.ones(len(tokens), dtype=np.int64)          # an empty row is scored as one padding step
    for i, t in enumerate(tokens):
        ids = [ck["stoi"].get(c, 1) for c in t[:ck["L"]]]
        X[i, :len(ids)] = ids
        n[i] = max(1, len(ids))
    X, n = torch.from_numpy(X), torch.from_numpy(n)
    with torch.no_grad():
        out = [torch.sigmoid(model(X[i:i + bs], n[i:i + bs]).double()) for i in range(0, len(X), bs)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    df = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
    cols = {c.strip().lower(): c for c in df.columns}
    kind = next((k for k in ("url", "events") if k in cols), None)
    if kind is None:
        sys.exit(f"Input needs a column 'url' or 'events'; found {list(df.columns)}")
    model, ck = load(kind)
    s = score(kind, df[cols[kind]].fillna("").astype(str), model, ck)
    df["score"] = s
    df["alert"] = (s >= ck["threshold"]).astype(int)
    df.to_csv(sys.argv[2], index=False)
    print(f"{'CharCNN' if kind == 'url' else 'LogLSTM'}: {len(df)} rows, threshold {ck['threshold']:.4f}, "
          f"{df.alert.sum()} alerts -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
