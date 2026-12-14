"""Generate the data, train the CNN and the feature baseline, and write results and figures.

    python train.py            # full run, about 20 to 40 minutes on a laptop CPU
    python train.py --quick    # small run to check that everything works
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rfclass import signals as S
from rfclass.features import features
from rfclass.model import IQNet, n_params

ROOT = Path(__file__).parent
SNRS = list(range(-10, 21, 2))
INK, CNN_C, BASE_C, GRID = "#172331", "#0A7488", "#B4275F", "#D9E0DA"


def accuracy_by_snr(pred, y, s):
    return {int(v): float(np.mean(pred[s == v] == y[s == v])) for v in sorted(set(s.tolist()))}


def train_cnn(Xtr, ytr, Xva, yva, epochs, seed, log):
    torch.manual_seed(seed)
    model = IQNet(len(S.CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    tr = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=256, shuffle=True)
    Xva_t = torch.from_numpy(Xva)
    hist, best, best_state = [], -1.0, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for xb, yb in tr:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
            n += len(yb)
        va_acc = float(np.mean(predict(model, Xva_t) == yva))
        hist.append({"epoch": ep, "train_loss": total / n, "val_acc": va_acc, "seconds": time.time() - t0})
        log(f"epoch {ep:2d}  loss {total / n:.3f}  val acc {va_acc:.3f}  {time.time() - t0:.0f}s")
        if va_acc > best:
            best, best_state = va_acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict(model, X):
    model.eval()
    X = torch.as_tensor(X)
    return torch.cat([model(X[i:i + 1024]).argmax(1) for i in range(0, len(X), 1024)]).numpy()


def plot_examples(path):
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.6))
    for i, name in enumerate(S.CLASSES):
        x = S.add_awgn(S.clean_signal(name, rng), 20, rng)
        ax = axes[0, i]
        ax.plot(x.real[:96], color=CNN_C, lw=1)
        ax.plot(x.imag[:96], color=BASE_C, lw=1)
        ax.set_title(name, color=INK, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        ax = axes[1, i]
        pts = x
        if name not in ("GFSK", "2FSK"):
            # matched filter, then keep the sample phase with the most energy: one point per symbol
            y = np.convolve(x, S.rrc_taps(), mode="same")
            k = max(range(S.SPS), key=lambda o: np.mean(np.abs(y[o::S.SPS]) ** 2))
            pts = y[k::S.SPS] / np.sqrt(np.mean(np.abs(y[k::S.SPS]) ** 2))
        ax.scatter(pts.real, pts.imag, s=9 if len(pts) < 100 else 4, color=INK, alpha=.7)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        lim = 1.9 if name != "64QAM" else 1.7
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    axes[0, 0].set_ylabel("I and Q over time", fontsize=10)
    axes[1, 0].set_ylabel("I against Q\n(symbol instants)", fontsize=10)
    fig.suptitle("What each class looks like at 20 dB SNR (no carrier offset)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_accuracy(path, cnn, base):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(list(cnn), list(cnn.values()), "o-", color=CNN_C, lw=2.2, label="1D CNN on raw I/Q")
    ax.plot(list(base), list(base.values()), "s--", color=BASE_C, lw=1.8, label="Cumulant features + gradient boosting")
    ax.axhline(1 / len(S.CLASSES), color="#8A97A3", lw=1, ls=":")
    ax.text(-10, 1 / len(S.CLASSES) + .015, "random guess", color="#6B7884", fontsize=9)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Test accuracy"); ax.set_ylim(0, 1.02)
    ax.grid(color=GRID); ax.legend(loc="lower right", frameon=False)
    ax.set_title("Accuracy against noise level, 8 classes", color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion(path, y, pred, title):
    cm = confusion_matrix(y, pred, labels=range(len(S.CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(8), S.CLASSES, rotation=45, ha="right"); ax.set_yticks(range(8), S.CLASSES)
    for i in range(8):
        for j in range(8):
            if cm[i, j] >= .01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > .55 else INK)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return cm


def plot_training(path, hist):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ep = [h["epoch"] for h in hist]
    ax.plot(ep, [h["train_loss"] for h in hist], color=INK, label="training loss")
    ax2 = ax.twinx()
    ax2.plot(ep, [h["val_acc"] for h in hist], color=CNN_C, label="validation accuracy")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax2.set_ylabel("accuracy")
    ax.grid(color=GRID); fig.legend(loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    n_tr, n_va, n_te, epochs = (40, 10, 20, 2) if args.quick else (600, 100, 200, args.epochs)
    out = ROOT / ("results-quick" if args.quick else "results")
    figs = ROOT / ("figures-quick" if args.quick else "figures")
    out.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.time()
    Xtr, ytr, _ = S.make_dataset(n_tr, SNRS, seed=1)
    Xva, yva, _ = S.make_dataset(n_va, SNRS, seed=2)
    Xte, yte, ste = S.make_dataset(n_te, SNRS, seed=3)
    log(f"data: train {len(Xtr)}, val {len(Xva)}, test {len(Xte)} examples, {time.time() - t0:.0f}s")

    t1 = time.time()
    base = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    base.fit(features(Xtr), ytr)
    base_pred = base.predict(features(Xte))
    log(f"baseline trained in {time.time() - t1:.0f}s, test acc {np.mean(base_pred == yte):.3f}")

    t2 = time.time()
    model, hist = train_cnn(Xtr, ytr, Xva, yva, epochs, seed=0, log=log)
    cnn_train_s = time.time() - t2
    cnn_pred = predict(model, Xte)
    log(f"cnn trained in {cnn_train_s / 60:.1f} min, test acc {np.mean(cnn_pred == yte):.3f}")

    cnn_snr, base_snr = accuracy_by_snr(cnn_pred, yte, ste), accuracy_by_snr(base_pred, yte, ste)
    hi = ste >= 10
    plot_examples(figs / "examples.png")
    plot_accuracy(figs / "accuracy_vs_snr.png", cnn_snr, base_snr)
    cm_hi = plot_confusion(figs / "confusion_10db_up.png", yte[hi], cnn_pred[hi], "CNN confusion matrix, SNR 10 to 20 dB")
    cm_0 = plot_confusion(figs / "confusion_0db.png", yte[ste == 0], cnn_pred[ste == 0], "CNN confusion matrix, SNR 0 dB")
    plot_training(figs / "training.png", hist)
    torch.save(model.state_dict(), out / "model.pt")

    results = {
        "classes": S.CLASSES,
        "setup": {"samples_per_symbol": S.SPS, "length": S.LENGTH, "rrc_beta": S.RRC_BETA,
                  "max_cfo_cycles_per_sample": S.MAX_CFO, "snrs_db": SNRS,
                  "train_per_class_per_snr": n_tr, "val_per_class_per_snr": n_va, "test_per_class_per_snr": n_te,
                  "epochs": epochs, "cnn_parameters": n_params(model)},
        "machine": {"cpu": platform.processor(), "torch": torch.__version__, "threads": torch.get_num_threads()},
        "cnn": {"overall": float(np.mean(cnn_pred == yte)), "snr_10_up": float(np.mean(cnn_pred[hi] == yte[hi])),
                "by_snr": cnn_snr, "train_minutes": cnn_train_s / 60,
                "per_class_recall_10_up": dict(zip(S.CLASSES, np.diag(cm_hi).round(3).tolist())),
                "per_class_recall_0db": dict(zip(S.CLASSES, np.diag(cm_0).round(3).tolist()))},
        "baseline": {"overall": float(np.mean(base_pred == yte)), "snr_10_up": float(np.mean(base_pred[hi] == yte[hi])),
                     "by_snr": base_snr},
        "history": hist,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "train_log.txt").write_text("\n".join(lines) + "\n")
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
