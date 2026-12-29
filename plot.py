"""從作業附檔重畫報告五張圖，執行 python plot.py。"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
BLUE, ORANGE = "#185578", "#b3512f"
MODELS = [("cnn", BLUE, "o"), ("qcnn", ORANGE, "^")]


def set_font():
    # Windows、macOS、Linux 常見的中文字型。缺字型時改用英文。
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Microsoft JhengHei", "PingFang TC", "Heiti TC", "Noto Sans CJK TC",
                 "Noto Sans CJK JP", "Noto Sans CJK SC", "Microsoft YaHei"]:
        if font in fonts:
            plt.rcParams["font.family"] = [font, "DejaVu Sans"]
            return True
    return False


def label(zh, en):
    return zh if chinese else en


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", dpi=245, pad_inches=0.06)
    plt.close(fig)
    print(OUT / name)


def samples():
    # 原始 NPZ 的蘋果和星星分別為 0 和 2，最後一個完成度是完整圖。
    with np.load(ROOT / "data/train.npz") as data:
        images, labels = data["x"][:, -1], data["y"]
    fig, axes = plt.subplots(2, 6, figsize=(7.5, 2.55))
    for row, value in enumerate([0, 2]):
        indices = np.flatnonzero(labels == value)[:6]
        for ax, idx in zip(axes[row], indices):
            ax.imshow(images[idx], cmap="gray", interpolation="nearest")
            ax.axis("off")
        ax = axes[row, 0]
        ax.text(-0.1, 0.5, ["Apple", "Star"][row], ha="right", transform=ax.transAxes)
    save(fig, "01_samples.png")


def gates():
    # 依照 main.py 的 U_SO4 和 Pooling_ansatz1 畫出兩個局部單元。
    fig, axes = plt.subplots(1, 2, figsize=(8, 1.75), gridspec_kw={"width_ratios": [5, 3]})
    for i, ax in enumerate(axes):
        color = [BLUE, ORANGE][i]
        ax.axis("off")
        ax.set_ylim(1.48, -0.85)
        ax.set_xlim(-1, 4.5 - 2*i)
        for y, wire in enumerate(["ab", "dk"][i]):
            ax.plot([-0.55, 4.5 - 2*i], [y, y], color="gray", zorder=0)
            ax.text(-0.7, y, wire, va="center", ha="center")
        title = [label("量子卷積", "Convolution"), label("量子池化", "Pooling")][i]
        ax.text(2-i, -0.55, title, ha="center", color=color)
        for x in ([1, 3] if i == 0 else [0, 2]):
            ax.plot([x, x], [0, 1], color=color)
            ax.scatter(x, 0, color=color, s=30)
            if i == 0:
                ax.text(x, 1, "⊕", ha="center", va="center", fontsize=19, color=BLUE,
                        bbox=dict(fc="white", ec="none", pad=0))
        if i == 0:
            boxes = [(x, y, f"RY(θ{x+y+1})") for x in [0, 2, 4] for y in [0, 1]]
        else:
            boxes = [(0, 1, "RZ(α)"), (1, 0, "X"), (2, 1, "RX(β)")]
        for x, y, text in boxes:
            ax.text(x, y, text, ha="center", va="center", fontsize=9,
                    bbox=dict(fc="white", ec=color, pad=3))
    save(fig, "02_gates.png")


def circuit():
    # 每一對代表一個完整單元。池化配對順序為（控制端，保留端）。
    layers = [
        [(0, 7), (0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (3, 4), (5, 6)],
        [(1, 0), (3, 2), (5, 4), (7, 6)],
        [(0, 6), (0, 2), (4, 6), (2, 4)],
        [(2, 0), (6, 4)],
        [(0, 4)],
        [(0, 4)],
    ]
    fig, ax = plt.subplots(figsize=(9, 3.75))
    ax.axis("off")
    for q, end in enumerate([19, 8, 16, 9, 21, 10, 17, 11]):
        ax.text(-0.45, q, f"q{q}", ha="right", va="center")
        ax.plot([-0.3, end], [q, q], color="#93a5b4", lw=1, zorder=0)
    names = label(["卷積 1", "池化 1", "卷積 2", "池化 2"], ["Conv 1", "Pool 1", "Conv 2", "Pool 2"])
    x = 0
    for i, pairs in enumerate(layers):
        pool = i % 2 == 1
        color = ORANGE if pool else BLUE
        center = x + (len(pairs)-1)/2
        if i == 5:
            center += 0.35
        ax.text(center, -0.9, (names + ["C3", "P3"])[i], ha="center", color=color)
        for a, b in pairs:
            ax.plot([x, x], [a, b], color=color)
            ax.scatter(x, a, color=color, s=22)
            ax.scatter(x, b, color=color, s=60, marker="s" if pool else "o")
            x += 1
    ax.text(20.15, 3.65, label("讀出", "Readout"), ha="center")
    ax.set_ylim(7.45, -1.4)
    save(fig, "03_circuit.png")


def read_csv(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def accuracy():
    rows = read_csv("test-results.csv")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, (model, color, marker) in enumerate(MODELS):
        for j, n in enumerate([25, 100, 200]):
            group = [r for r in rows if r["model"] == model and int(r["n"]) == n]
            values = np.array([float(r["accuracy"]) * 100 for r in group])
            # 略微錯開同組各點，短橫線標記平均值。
            x = j + (i - 0.5)*0.27
            ax.scatter(x + np.linspace(-0.067, 0.067, len(values)), values, color=color,
                       s=23, marker=marker, label=model.upper() if j == 0 else None)
            ax.plot([x-0.104, x+0.104], [values.mean()]*2, color=color, lw=2)
    ax.set(xticks=[0, 1, 2], xticklabels=["25", "100", "200"], ylim=(74, 101),
           ylabel=label("測試準確率（%）", "Test accuracy (%)"),
           xlabel=label("每類訓練張數", "Training images per class"))
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower center", ncol=2, frameon=False)
    save(fig, "04_accuracy.png")


def convergence():
    rows = read_csv("milestones.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.65), layout="constrained")
    titles = [label("驗證準確率（%）", "Validation accuracy (%)"), label("驗證 NLL", "Validation NLL")]
    for i, (model, color, marker) in enumerate(MODELS):
        group = sorted([r for r in rows if r["model"] == model], key=lambda r: int(r["epoch"]))
        epochs = [int(r["epoch"]) for r in group]
        for j, key in enumerate(["validation_accuracy_mean", "validation_nll_mean"]):
            values = [float(r[key]) * [100, 1][j] for r in group]
            axes[j].plot(epochs, values, marker + ["-", "--"][i], color=color, label=model.upper())
            axes[j].set(xticks=epochs, xlabel="Epoch", title=titles[j])
            axes[j].grid(alpha=0.18)
    axes[1].legend(loc="center right", frameon=False)
    save(fig, "05_convergence.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    chinese = set_font()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    samples()
    gates()
    circuit()
    accuracy()
    convergence()
