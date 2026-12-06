"""Vẽ các hình bổ sung cho báo cáo từ kết quả đã có (không huấn luyện lại).

Chạy từ gốc repo: python make_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
LAB1, LAB2, LAB3 = ROOT / "Lab 1", ROOT / "Lab 2", ROOT / "Lab 3"

# Cùng bảng màu đã kiểm chứng của Lab 2 (src/lab_2/evaluation.py) để các hình đồng bộ.
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("Đã lưu", path.relative_to(ROOT))
    return path


def flow(path, title, boxes, colors, width=2.3, note=None):
    """Sơ đồ khối nằm ngang: mỗi khối là (tiêu đề, dòng phụ)."""
    gap = 0.55
    total = len(boxes) * width + (len(boxes) - 1) * gap
    fig, ax = plt.subplots(figsize=(total * 0.95, 2.6 if note else 2.2), facecolor=SURFACE)
    ax.set_xlim(-0.1, total + 0.1)
    ax.set_ylim(-0.75 if note else -0.1, 1.45)
    ax.axis("off")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    for i, ((head, sub), color) in enumerate(zip(boxes, colors)):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, 0.1), width, 1.1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="white", edgecolor=color, linewidth=2))
        ax.add_patch(FancyBboxPatch((x, 0.98), width, 0.22, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=color, edgecolor=color, linewidth=2))
        ax.text(x + width / 2, 1.09, head, ha="center", va="center", color="white",
                fontsize=9.5, fontweight="bold")
        ax.text(x + width / 2, 0.54, sub, ha="center", va="center", color=INK, fontsize=8.5,
                linespacing=1.4)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.05, 0.65), (x - 0.05, 0.65),
                                         arrowstyle="-|>", mutation_scale=14, color=MUTED, linewidth=1.5))
    if note:
        ax.text(0, -0.35, note, ha="left", va="center", color=MUTED, fontsize=8.5, style="italic")
    return save(fig, path)


def workflow():
    flow(ROOT / "workflow_diagram.png", "Experimental workflow shared by Lab 1-3", [
        ("1. Specification", "docs/: data, model,\ntraining, KPI targets"),
        ("2. Implementation", "src/ modules\n+ unit tests"),
        ("3. Smoke test", "1-2 batches / 1 epoch\nshape, loss, gradient"),
        ("4. Full run", "train + validation\n5 checkpoint milestones"),
        ("5. Verification", "test once on best,\ncompare against KPI"),
    ], [BLUE, BLUE, AMBER, GREEN, ORANGE])


def architectures():
    flow(LAB1 / "outputs" / "architecture.png", "Lab 1 - FashionMLP (669,706 parameters, all trainable)", [
        ("Input", "grayscale image\n1 x 28 x 28"),
        ("Flatten", "vector 784"),
        ("Linear + ReLU", "784 -> 512"),
        ("Linear + ReLU", "512 -> 512"),
        ("Linear", "512 -> 10 logits"),
    ], [MUTED, MUTED, BLUE, BLUE, ORANGE], width=1.9)
    flow(LAB2 / "reports" / "figures" / "architecture.png",
         "Lab 2 - Transfer learning on CIFAR-10 (frozen backbone, only the head is trained)", [
             ("Input", "RGB image 32x32\nresized to 224x224"),
             ("Frozen backbone", "ImageNet weights\nResNet18 / DenseNet121"),
             ("Features", "512 (ResNet18)\n1024 (DenseNet121)"),
             ("New head", "Dropout(0.2)\nLinear -> 10"),
             ("Output", "10 logits\nsoftmax in demo"),
         ], [MUTED, BLUE, BLUE, ORANGE, MUTED],
         note="Trainable parameters: ResNet18 5,130 / 11,181,642;  DenseNet121 10,250 / 6,964,106.")
    flow(LAB3 / "reports" / "figures" / "architecture.png",
         "Lab 3 - Fine-tuning distilbert-base-uncased on IMDB (all 66,955,010 parameters trained)", [
             ("Review text", "<br /> removed"),
             ("Tokenizer", "WordPiece, uncased\nmax_length 256"),
             ("DistilBERT", "6 Transformer layers\nhidden size 768"),
             ("Classifier head", "Linear 768->768, ReLU\nDropout 0.2, Linear 768->2"),
             ("Output", "NEGATIVE / POSITIVE\nlogits"),
         ], [MUTED, AMBER, BLUE, ORANGE, MUTED], width=2.5)


def lab1_confusion_matrix():
    config = json.loads((LAB1 / "outputs" / "run_004" / "config.json").read_text(encoding="utf-8"))
    classes = config["classes"]
    matrix = [[0] * len(classes) for _ in classes]
    with open(LAB1 / "outputs" / "run_004" / "predictions.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            matrix[int(row["true_label"])][int(row["predicted_label"])] += 1
    correct = sum(matrix[i][i] for i in range(len(classes)))
    assert sum(map(sum, matrix)) == 10000 and correct == 8770, "Khác metrics.json của run_004"

    fig, ax = plt.subplots(figsize=(8, 7), facecolor=SURFACE)
    ax.imshow(matrix, cmap="Blues")
    peak = max(map(max, matrix))
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center", fontsize=8,
                    color="white" if value > peak / 2 else INK)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", color=MUTED)
    ax.set_yticks(range(len(classes)), classes, color=MUTED)
    ax.set_xlabel("Predicted label", color=MUTED)
    ax.set_ylabel("True label", color=MUTED)
    ax.set_title("Lab 1 - Confusion matrix, run_004 best.pth, 10,000 test images",
                 loc="left", color=INK, fontsize=11)
    path = save(fig, LAB1 / "outputs" / "confusion_matrix_run_004.png")
    return path, matrix


def lab3_demo():
    demo = json.loads((LAB3 / "reports" / "metrics.json").read_text(encoding="utf-8"))["demo"]
    fig, ax = plt.subplots(figsize=(9, 3), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels = [f'"{d["sentence"][:48]}..."' if len(d["sentence"]) > 50 else f'"{d["sentence"]}"' for d in demo]
    for i, d in enumerate(demo):
        ax.barh(i, d["confidence"] * 100, height=0.5, color=BLUE if d["prediction"] == "POSITIVE" else ORANGE)
        verdict = "no ground truth" if d["truth"] is None else ("correct" if d["correct"] else "wrong")
        ax.text(d["confidence"] * 100 + 1, i, f'{d["prediction"]} {d["confidence"]:.2%} ({verdict})',
                va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(demo)), labels, color=MUTED, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 135)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel("Confidence of predicted label (%)", color=MUTED)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Lab 3 - Demo of the fine-tuned model (blue = POSITIVE, orange = NEGATIVE)",
                 loc="left", color=INK, fontsize=11)
    save(fig, LAB3 / "reports" / "figures" / "demo_predictions.png")


def main():
    workflow()
    architectures()
    cm_path, _ = lab1_confusion_matrix()
    lab3_demo()
    # Lab 1 yêu cầu mỗi file trong outputs/ có sidecar .prov.json (tools/check_provenance.py).
    sys.path.insert(0, str(LAB1 / "src"))
    from run_tracking import record_artifact

    sidecars = [record_artifact(cm_path, specs=["docs/requirements/3_5_evaluate.md"],
                    inputs=[LAB1 / "outputs" / "run_004" / "predictions.csv"],
                    note="Report figure built from run_004 predictions.csv; no retraining"),
                record_artifact(LAB1 / "outputs" / "architecture.png", specs=["docs/requirements/3_3_build_model.md"],
                    note="Report diagram of FashionMLP; not training evidence")]
    for sidecar in sidecars:  # script nằm ngoài Lab 1 nên run_tracking ghi đường dẫn tuyệt đối của máy
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data["produced_by"] = "../make_figures.py"
        sidecar.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
