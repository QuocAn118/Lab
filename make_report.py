"""Tạo báo cáo Word cho Lab 1-3 từ số liệu và hình đã có trong repo.

Chạy từ gốc repo (sau make_figures.py): python make_report.py
Cần report_members.json (họ tên, MSSV) ở gốc repo; file này không được commit.
"""
import ast
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
LAB1, LAB2, LAB3 = ROOT / "Lab 1", ROOT / "Lab 2", ROOT / "Lab 3"
OUTPUT = ROOT / "Report_Lab_Group 4.docx"
FONT, CODE_FONT = "Times New Roman", "Consolas"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_of(path, name):
    """Mã nguồn đúng như trong repo của một hàm/lớp cấp module."""
    text = Path(path).read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        if getattr(node, "name", None) == name:
            return ast.get_source_segment(text, node)
    raise KeyError(f"Không thấy {name} trong {path}")


def pct(x, digits=2):
    return f"{x * 100:.{digits}f}%"


# ---------------------------------------------------------------- tiện ích định dạng
class Report:
    def __init__(self):
        self.doc = Document()
        self.figure_no = 0
        self.table_no = 0
        style = self.doc.styles["Normal"]
        style.font.name = FONT
        style.font.size = Pt(12)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.3
        for level, size in ((1, 16), (2, 14), (3, 12.5)):
            heading = self.doc.styles[f"Heading {level}"]
            heading.font.name = FONT
            heading.font.size = Pt(size)
            heading.font.bold = True
            heading.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            heading.element.rPr.rFonts.set(qn("w:ascii"), FONT)
            heading.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
            heading.paragraph_format.space_before = Pt(12 if level > 1 else 18)
            heading.paragraph_format.keep_with_next = True
        section = self.doc.sections[0]
        section.page_height, section.page_width = Cm(29.7), Cm(21)
        section.top_margin = section.bottom_margin = Cm(2)
        section.left_margin, section.right_margin = Cm(3), Cm(2)

    def h(self, text, level=1):
        return self.doc.add_heading(text, level)

    def p(self, text="", bold_prefix=None, align=None, italic=False, size=None):
        para = self.doc.add_paragraph()
        if bold_prefix:
            para.add_run(bold_prefix).bold = True
        run = para.add_run(text)
        run.italic = italic
        if size:
            run.font.size = Pt(size)
        if align is not None:
            para.alignment = align
        else:
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return para

    def bullets(self, items):
        for item in items:
            para = self.doc.add_paragraph(style="List Bullet")
            if isinstance(item, tuple):
                para.add_run(item[0]).bold = True
                para.add_run(item[1])
            else:
                para.add_run(item)

    def caption(self, text):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(text)
        run.italic = True
        run.font.size = Pt(10.5)
        return para

    def figure(self, path, text, width=15.5):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(path), width=Cm(width))
        self.figure_no += 1
        self.caption(f"Figure {self.figure_no}. {text} (source: {path.relative_to(ROOT).as_posix()})")

    def table(self, header, rows, text=None, widths=None, font_size=10):
        if text:
            self.table_no += 1
            cap = self.caption(f"Table {self.table_no}. {text}")
            cap.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, value in zip(table.rows[0].cells, header):
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(value))
            run.bold = True
            run.font.size = Pt(font_size)
            shade(cell, "DCE6F1")
        for row in rows:
            cells = table.add_row().cells
            for cell, value in zip(cells, row):
                cell.text = ""
                run = cell.paragraphs[0].add_run(str(value))
                run.font.size = Pt(font_size)
        for row in table.rows:
            for cell in row.cells:
                cell.paragraphs[0].paragraph_format.space_after = Pt(0)
                cell.paragraphs[0].paragraph_format.line_spacing = 1.0
            if widths:
                for cell, width in zip(row.cells, widths):
                    cell.width = Cm(width)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
        return table

    def code(self, source, title):
        cap = self.p(title, italic=True, size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT)
        cap.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=1)
        table.style = "Table Grid"
        cell = table.rows[0].cells[0]
        shade(cell, "F4F4F2")
        para = cell.paragraphs[0]
        para.paragraph_format.line_spacing = 1.0
        para.paragraph_format.space_after = Pt(0)
        for i, line in enumerate(source.splitlines()):
            if i:
                para.add_run().add_break()
            run = para.add_run(line.replace("\t", "    ") or " ")
            run.font.name = CODE_FONT
            run.element.rPr.rFonts.set(qn("w:hAnsi"), CODE_FONT)
            run.font.size = Pt(8.5)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def shade(cell, color):
    props = cell._tc.get_or_add_tcPr()
    fill = OxmlElement("w:shd")
    fill.set(qn("w:val"), "clear")
    fill.set(qn("w:color"), "auto")
    fill.set(qn("w:fill"), color)
    props.append(fill)


def page_border(section):
    """Khung đôi quanh trang bìa như mẫu của trường."""
    borders = OxmlElement("w:pgBorders")
    borders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "thinThickSmallGap")
        el.set(qn("w:sz"), "24")
        el.set(qn("w:space"), "24")
        el.set(qn("w:color"), "auto")
        borders.append(el)
    sect_pr = section._sectPr
    # pgBorders phải đứng sau pgMar theo lược đồ OOXML.
    sect_pr.find(qn("w:pgMar")).addnext(borders)


def add_field(paragraph, instruction):
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, instruction), ("separate", None), (None, "1"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
            if kind == "begin":
                el.set(qn("w:dirty"), "true")  # Word cập nhật trường khi mở file
        else:
            el = OxmlElement("w:instrText" if text != "1" else "w:t")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


# ---------------------------------------------------------------- trang bìa, mục lục
def cover(r, members):
    doc = r.doc

    def line(text, size, bold=True, italic=False, before=0, after=4):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(before)
        para.paragraph_format.space_after = Pt(after)
        run = para.add_run(text)
        run.bold, run.italic = bold, italic
        run.font.size = Pt(size)
        return para

    line("MINISTRY OF CONSTRUCTION", 13, before=12)
    line("UNIVERSITY OF TRANSPORT HO CHI MINH CITY", 13)
    logo = doc.add_paragraph()
    logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    logo.paragraph_format.space_before = Pt(10)
    logo.add_run().add_picture(str(ROOT / "uth_logo.png"), width=Cm(8))
    line("LAB REPORT: LAB 1 – LAB 3", 18, before=60, after=10)
    for subtitle in ("FASHIONMNIST MLP", "CIFAR-10 TRANSFER LEARNING", "IMDB DISTILBERT FINE-TUNING"):
        line(subtitle, 15, after=2)
    line("Course: Deep Learning (Học sâu) – Class code: 012012710502", 12, bold=False, before=36)

    info = doc.add_table(rows=0, cols=2)
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    rows = [("Lecturer:", "PhD. Nguyen Thi Khanh Tien"), ("Group:", "Group 04"), ("Members:", "")]
    rows += [("", f"{name} – {student_id}") for name, student_id in members]
    for label, value in rows:
        cells = info.add_row().cells
        cells[0].width, cells[1].width = Cm(3), Cm(8.5)
        for cell, text in ((cells[0], label), (cells[1], value)):
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(2)
            run = para.add_run(text)
            run.bold = cell is cells[0] or label in ("Lecturer:", "Group:")
            run.font.size = Pt(12)

    line("Ho Chi Minh City, 12/2026", 12, bold=False, italic=True, before=48)

    body = doc.add_section(WD_SECTION.NEW_PAGE)
    page_border(doc.sections[0])  # thêm sau add_section để phần thân không chép khung
    footer = body.footer
    footer.is_linked_to_previous = False
    para = footer.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(para, "PAGE")


def contents(r):
    para = r.doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run("TABLE OF CONTENTS")
    run.bold = True
    run.font.size = Pt(16)
    add_field(r.doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u')
    r.p("If the table of contents is empty, right-click it in Word and choose “Update Field”.",
        italic=True, size=10)
    r.page_break()


def introduction(r):
    r.h("Introduction")
    r.p("This report presents the experimental part of three Deep Learning labs carried out by Group 04. "
        "Lab 1 trains a multilayer perceptron on FashionMNIST, Lab 2 applies transfer learning with "
        "ImageNet-pretrained CNNs to CIFAR-10, and Lab 3 fine-tunes the DistilBERT Transformer on the IMDB "
        "movie-review dataset with Hugging Face. Theory is out of scope; every number below is copied from "
        "the metrics, logs and figures saved by the code in the repository, and no result was retrained "
        "for this report.")
    r.p("All three labs follow the same five-step workflow (Figure 1). Each lab is first specified in its "
        "docs/ folder (data contract, model, training settings and KPI targets), then implemented as Python "
        "modules with unit tests. A smoke test on one or two batches checks tensor shapes, finite loss and "
        "gradients before any full run. A full run trains with validation after every epoch and saves five "
        "checkpoint milestones (final_epoch, best_val_loss, best_val_acc, best_val_pause and best). "
        "Finally the test set is evaluated only once, on the checkpoint chosen by validation, and the "
        "results are compared with the KPI targets.")
    r.figure(ROOT / "workflow_diagram.png", "Experimental workflow shared by the three labs")


# ---------------------------------------------------------------- Lab 1
def lab1(r):
    runs = list(csv.DictReader(open(LAB1 / "outputs" / "compare_runs.csv", encoding="utf-8")))
    perf = load_json(LAB1 / "outputs" / "run_004" / "performance.json")
    demo = load_json(LAB1 / "outputs" / "demo_example.json")
    epochs = {"run_001": 6, "run_002": 8, "run_003": 4, "run_004": 4}  # docs/evaluation.md

    r.h("Lab 1 – FashionMNIST Classification with an MLP")
    r.h("1.1 Objective", 2)
    r.p("Build a complete PyTorch pipeline that classifies 28×28 grayscale clothing images from FashionMNIST "
        "into 10 classes, then compare four training configurations (network size, learning rate and "
        "optimizer) and report accuracy, training time, inference time and memory.")

    r.h("1.2 Data", 2)
    r.p("The 60,000 original training images are split with a fixed random permutation (seed 42) into "
        "54,000 training and 6,000 validation images; the 10,000 test images are kept separate. The only "
        "transform is ToTensor(), which gives float32 tensors of shape [1, 28, 28] with values in [0, 1]. "
        "DataLoaders use batch size 64 and only the training loader is shuffled. The split indices and "
        "SHA-256 hashes of the raw files are stored so the split can be reproduced and audited.")
    r.table(["Split", "Images", "Source", "Use"], [
        ["Train", "54,000", "Original train set", "Gradient updates"],
        ["Validation", "6,000", "Original train set", "Checkpoint selection, early stopping"],
        ["Test", "10,000", "Original test set", "Evaluated once on the best checkpoint"],
    ], "FashionMNIST splits used in Lab 1")
    r.figure(LAB1 / "data" / "reports" / "data_samples.png", "The first 16 training images with their labels", 11)
    r.code(source_of(LAB1 / "data" / "data_pipeline.py", "create_dataloaders"),
           "Code 1.1 – Building the three DataLoaders (Lab 1/data/data_pipeline.py)")

    r.h("1.3 Model", 2)
    r.p("FashionMLP flattens the image to a 784-dimensional vector and passes it through two hidden layers "
        "with ReLU, ending in 10 logits. With hidden sizes [512, 512] the model has 669,706 trainable "
        "parameters; the smaller variant [256, 128] used in run_002 has 235,146.")
    r.figure(LAB1 / "outputs" / "architecture.png", "FashionMLP architecture")
    r.code(source_of(LAB1 / "src" / "model.py", "FashionMLP"), "Code 1.2 – FashionMLP (Lab 1/src/model.py)")

    r.h("1.4 Training setup", 2)
    r.table(["Setting", "Value"], [
        ["Loss", "CrossEntropyLoss"],
        ["Baseline optimizer", "SGD, learning rate 0.001, momentum 0.9"],
        ["Batch size / max epochs", "64 / 10"],
        ["Early stopping", "Patience 2 epochs, minimum improvement 0.01 in validation accuracy"],
        ["Seed / device", "42 / NVIDIA GeForce RTX 5060 Laptop GPU"],
        ["Checkpoints per run", "final_epoch, best_val_loss, best_val_acc, best_val_pause, best"],
        ["Smoke run (smoke_001)", "1 epoch on 512 train / 256 validation / 256 test images"],
    ], "Lab 1 training configuration", widths=[5, 10])
    r.p("Each epoch runs the same function in training mode (with an optimizer) and in evaluation mode "
        "(without one). The loss is averaged per sample so that a smaller last batch is weighted correctly, "
        "and training stops with an error if the loss becomes NaN or infinite.")
    r.code(source_of(LAB1 / "src" / "train.py", "run_epoch"), "Code 1.3 – One pass over a DataLoader (Lab 1/src/train.py)")

    r.h("1.5 Experiments and results", 2)
    r.p("Four normal runs change one factor at a time from the baseline. The best run is chosen by "
        "validation accuracy, never by test accuracy. All runs stopped early under the patience rule.")
    names = {"run_001": "Baseline", "run_002": "Smaller hidden layers", "run_003": "SGD lr 0.01", "run_004": "Adam lr 0.001"}
    r.table(["Run", "Change", "Hidden", "Optimizer / LR", "Epochs", "Best val acc", "Test acc", "Test loss", "Train (s)"],
            [[x["run_id"], names[x["run_id"]], x["hidden_dims"], f'{x["optimizer"]} / {x["learning_rate"]}',
              epochs[x["run_id"]], pct(float(x["best_val_accuracy"])), pct(float(x["test_accuracy"])),
              f'{float(x["test_loss"]):.4f}', f'{float(x["train_seconds"]):.1f}'] for x in runs],
            "Comparison of the four Lab 1 runs (source: Lab 1/outputs/compare_runs.csv)", font_size=9)
    r.figure(LAB1 / "outputs" / "compare_loss.png", "Training and validation loss of the four runs")
    r.bullets([
        ("Selected model: ", "run_004 (Adam, lr 0.001) has the highest validation accuracy, 88.10%, and reaches "
         f"{pct(perf['accuracy']['test_accuracy'])} on the test set (8,770 / 10,000 correct)."),
        ("Learning rate: ", "raising the SGD learning rate from 0.001 to 0.01 (run_003) improves test accuracy "
         "from 82.53% to 86.67% and needs only 4 epochs."),
        ("Model size: ", "the [256, 128] network has 2.8× fewer parameters and a 0.94 MB checkpoint instead of "
         "2.68 MB, with similar accuracy to the baseline (82.71% vs 82.53%); it trained for 8 epochs, so its "
         "total training time was not shorter."),
        ("Overfitting: ", "training and validation loss both decreased over the epochs that were run; no epoch "
         "showed validation loss rising while training loss fell."),
        ("Limitation: ", "each configuration was run once with seed 42, so the ranking is not a statistical claim."),
    ])
    r.figure(LAB1 / "outputs" / "run_004" / "loss_curve.png", "Loss curve of the selected run_004", 12)

    r.h("1.6 Evaluation of the selected model", 2)
    acc = perf["accuracy"]["per_class_accuracy"]
    r.table(["Class", "Accuracy", "Class", "Accuracy"],
            [[a, pct(acc[a], 1), b, pct(acc[b], 1)] for a, b in zip(list(acc)[:5], list(acc)[5:])],
            "Per-class test accuracy of run_004")
    r.figure(LAB1 / "outputs" / "confusion_matrix_run_004.png", "Confusion matrix of run_004 on the test set", 13)
    r.p("Shirt is the weakest class (68.1%). The confusion matrix shows that shirts are mostly confused with "
        "T-shirt/top (146 images), Pullover (75) and Coat (70), and Pullover is often predicted as Coat (127). "
        "These upper-body garments have similar silhouettes at 28×28 pixels. Footwear and bags are separated "
        "well, with errors only among Sandal, Sneaker and Ankle boot.")
    res = perf["resources"]
    r.table(["Metric", "Value"], [
        ["Trainable parameters", f"{res['num_parameters']:,}"],
        ["Best checkpoint size", f"{res['checkpoint_mb']:.2f} MB"],
        ["Training time", f"{perf['timing']['train_seconds']:.1f} s (4 epochs)"],
        ["Test inference time", f"{perf['timing']['inference_ms_per_image']:.3f} ms per image (batch 64)"],
        ["Peak GPU memory (PyTorch allocated)", f"{res['peak_gpu_memory_mb']:.1f} MB"],
    ], "Resources of run_004", widths=[7, 8])

    r.h("1.7 Demo", 2)
    r.p(f"The demo command loads best.pth of run_004 and classifies test image {demo['sample_index']}. The true "
        f"label is {demo['true_name']} and the model predicts {demo['predicted_name']}; the largest logit is "
        f"{max(demo['logits']):.2f}, well ahead of Sneaker ({demo['logits'][7]:.2f}) and Sandal "
        f"({demo['logits'][5]:.2f}). The figure below shows 16 fixed test images with true and predicted labels; "
        "wrong predictions are drawn in red.")
    r.code("python src/demo.py --run-id run_004 --index 0", "Code 1.4 – Demo command (run from Lab 1/)")
    r.figure(LAB1 / "outputs" / "demo_input.png", "Demo input: test image 0 (Ankle boot)", 5)
    r.figure(LAB1 / "outputs" / "run_004" / "prediction_samples.png", "Predictions of run_004 on 16 test images", 12)


# ---------------------------------------------------------------- Lab 2
def lab2(r):
    report = load_json(LAB2 / "reports" / "metrics.json")
    ev, data, runs = report["evaluation"], report["data"], report["training"]["runs"]
    best = runs[ev["best_run"]]

    r.h("Lab 2 – Transfer Learning with Pre-trained CNNs on CIFAR-10")
    r.h("2.1 Objective", 2)
    r.p("Use ImageNet-pretrained architectures from torchvision to classify CIFAR-10 images into 10 classes. "
        "Exercise 1 compares two architectures (ResNet18 and DenseNet121), Exercise 2 studies the effect of the "
        "learning rate and batch size, and Exercise 3 logs every run with TensorBoard. Runs were executed on "
        "a Tesla T4 GPU in Google Colab.")

    r.h("2.2 Data", 2)
    r.p("To keep GPU time reasonable, half of CIFAR-10 is used: 22,500 training and 2,500 validation images "
        "are drawn from the 50,000 original training images, and 5,000 test images from the 10,000 original "
        "test images, all with seed 42. Training images are augmented with a random horizontal flip and a "
        "random 32×32 crop with 4-pixel padding. All images are resized to 224×224 (the input size of the "
        "pretrained models) and normalized with the ImageNet mean and standard deviation.")
    r.table(["Split", "Images", "Smallest class", "Largest class"],
            [[name.capitalize(), f"{d['samples']:,}",
              f"{min(d['class_counts'].values())} ({min(d['class_counts'], key=d['class_counts'].get)})",
              f"{max(d['class_counts'].values())} ({max(d['class_counts'], key=d['class_counts'].get)})"]
             for name, d in data.items()],
            "CIFAR-10 subsets used in Lab 2 (source: Lab 2/reports/metrics.json)")
    r.code(source_of(LAB2 / "src" / "lab_2" / "data.py", "build_transform"),
           "Code 2.1 – Preprocessing and augmentation (Lab 2/src/lab_2/data.py)")

    r.h("2.3 Model", 2)
    r.p("Both backbones are loaded with weights=\"DEFAULT\" (ImageNet) and fully frozen. The original "
        "1,000-class layer is replaced by Dropout(0.2) followed by a Linear layer with 10 outputs, so only "
        "the new head is trained. Frozen BatchNorm layers stay in evaluation mode so their ImageNet "
        "statistics are not changed.")
    r.figure(LAB2 / "reports" / "figures" / "architecture.png", "Transfer learning architecture used in Lab 2")
    r.table(["Model", "Total parameters", "Trainable", "Feature size", "Checkpoint"], [
        ["ResNet18 (frozen)", "11,181,642", "5,130", "512", "44.8 MB"],
        ["DenseNet121 (frozen)", "6,964,106", "10,250", "1,024", "28.5 MB"],
    ], "Parameter counts after replacing the head (source: Lab 2/docs/model.md)")
    r.code(source_of(LAB2 / "src" / "lab_2" / "model.py", "build_model"),
           "Code 2.2 – Loading a pretrained model, freezing it and replacing the head (Lab 2/src/lab_2/model.py)")

    r.h("2.4 Training setup", 2)
    r.table(["Setting", "Value"], [
        ["Loss / optimizer", "CrossEntropyLoss / AdamW on trainable parameters, weight decay 1e-4"],
        ["Scheduler", "ReduceLROnPlateau on validation loss, patience 2"],
        ["Max epochs", "6"],
        ["Early stopping", "Patience 3 epochs, minimum improvement 0.01 in validation accuracy"],
        ["Seed / device", f"42 / {ev['device_name']}"],
        ["Logging", "TensorBoard: Loss/train every 50 batches; Loss/val, Accuracy/val, LearningRate per epoch"],
    ], "Lab 2 training configuration", widths=[4.5, 10.5])
    r.code(source_of(LAB2 / "src" / "lab_2" / "training.py", "train_one_epoch"),
           "Code 2.3 – One training epoch with TensorBoard logging (Lab 2/src/lab_2/training.py)")

    r.h("2.5 Experiments and results", 2)
    r.p("Each run changes a single factor relative to the ResNet18 baseline. Runs are compared on the 2,500 "
        "validation images only.")
    r.table(["Run", "Purpose", "Model", "LR", "Batch", "Epochs", "Best epoch", "Val acc", "Val loss", "s/epoch"],
            [[c["run"], {"resnet18_baseline": "Baseline", "densenet121": "Ex. 1: model",
                         "resnet18_lr1e-2": "Ex. 2: LR", "resnet18_bs128": "Ex. 2: batch"}[c["run"]],
              c["model"], c["learning_rate"], c["batch_size"], c["epochs_run"], c["best_epoch"],
              pct(c["val_accuracy"]), f"{c['val_loss']:.4f}", f"{c['seconds_per_epoch']:.1f}"]
             for c in ev["comparison"]],
            "Comparison of the four Lab 2 runs on the validation set", font_size=8.5)
    r.figure(LAB2 / "reports" / "figures" / "val_accuracy_by_run.png", "Validation accuracy per epoch for each run")
    r.bullets([
        ("Exercise 1 – architecture: ", "DenseNet121 reaches 88.24% validation accuracy, 3.44 percentage points above "
         "the ResNet18 baseline (84.80%), with lower validation loss (0.3455 vs 0.4216). It costs about 61% more "
         "training time per epoch (68.3 s vs 42.4 s). Its 1,024-dimensional features give the linear head more "
         "information than the 512 features of ResNet18."),
        ("Exercise 2 – learning rate: ", "lr 0.01 lowers validation accuracy to 83.52% and gives the highest, most "
         "unstable validation loss (0.5669); the step size is too large for the linear head to converge smoothly."),
        ("Exercise 2 – batch size: ", "batch 128 reaches 85.08%, only 0.28 points above the baseline. This gap is "
         "smaller than the ±1.4-point uncertainty of 2,500 validation images, so batch 128 is not shown to be better."),
        ("Limitation: ", "one seed per configuration; stronger conclusions would need several seeds."),
    ])
    r.p("Exercise 3: the four runs were logged to Lab 2/reports/runs/ and viewed in TensorBoard (figure below). "
        "The Loss/train curve of the lr 0.01 run is clearly noisier than the others.")
    r.figure(LAB2 / "reports" / "figures" / "tensorboard.png", "TensorBoard view of the four runs")

    r.h("2.6 Evaluation of the selected model", 2)
    test = ev["test_metrics"]
    r.p(f"DenseNet121 (epoch {ev['best_epoch']}) is selected by validation and evaluated once on the "
        f"{ev['test_samples']:,} test images: accuracy {pct(test['accuracy'])} "
        f"(±{test['accuracy_ci95_half_width'] * 100:.2f} points, 95% CI), macro F1 {test['macro_f1']:.4f}, "
        f"loss {test['loss']:.4f}. Test accuracy is close to the validation accuracy (88.24%), so the "
        "selection did not overfit the validation set.")
    r.figure(LAB2 / "reports" / "figures" / "loss_curve_best.png", "Training and validation loss of DenseNet121", 12)
    r.table(["Epoch", "Train loss", "Val loss", "Val acc", "LR", "Train (s)"],
            [[e["epoch"], f"{e['train_loss']:.4f}", f"{e['val_loss']:.4f}", pct(e["val_accuracy"]),
              e["learning_rate"], f"{e['train_seconds']:.1f}"] for e in best["epochs"]],
            "Training log of DenseNet121")
    acc = ev["per_class_accuracy"]
    keys = list(acc)
    r.table(["Class", "Accuracy", "Class", "Accuracy"],
            [[a, pct(acc[a]), b, pct(acc[b])] for a, b in zip(keys[:5], keys[5:])],
            "Per-class test accuracy of DenseNet121")
    r.figure(LAB2 / "reports" / "figures" / "confusion_matrix.png", "Confusion matrix of DenseNet121 on 5,000 test images", 13)
    r.p("Cat is the weakest class (75.41%), followed by bird and deer. The confusion matrix shows the expected "
        "animal pairs: cat↔dog (52 cats predicted as dog), deer→horse (34) and bird→deer/frog. Vehicle classes "
        "and frog are all above 89%; the main vehicle confusion is automobile→truck (32).")
    kpi = ev["kpi"]
    english = ["Validation accuracy", "Test accuracy", "Test macro F1", "Training time (s/epoch)",
               "Inference latency (ms/image)", "Peak VRAM (GB)", "Peak RAM (GB)"]
    r.table(["KPI", "Measured", "Target", "Result"],
            [[name, f"{k['value']:.4f}" if k["value"] < 1 else f"{k['value']:.2f}",
              ("≥ " if i < 3 else "≤ ") + str(k["target"]), "Pass" if k["status"] == "Đạt" else k["status"]]
             for i, (name, k) in enumerate(zip(english, kpi))],
            f"Lab 2 KPI check on {ev['device_name']} (latency p95: {ev['latency_ms']['p95']:.2f} ms)")

    r.h("2.7 Demo", 2)
    demo = report["demo"]
    r.p("The demo loads checkpoints/best.pth, applies the validation preprocessing and converts logits to "
        "probabilities with softmax. On the first three test images, two predictions are correct with more "
        "than 93% probability. The first image (true label ship) is wrong but uncertain: automobile 34.71%, "
        "ship 34.39% and truck 30.68%, so the correct class is a close second.")
    r.table(["Image", "Prediction", "Probability", "True label", "Correct"],
            [[f"Test image {i + 1}", d["prediction"], pct(d["confidence"]), d["truth"], "Yes" if d["correct"] else "No"]
             for i, d in enumerate(demo)], "Lab 2 demo predictions")
    r.code("python -m lab_2.demo\npython -m lab_2.demo --image \"path/to/image.jpg\"",
           "Code 2.4 – Demo commands (run from Lab 2/ with PYTHONPATH=src)")
    r.figure(LAB2 / "reports" / "figures" / "demo_probabilities.png", "Class probabilities for the three demo images")


# ---------------------------------------------------------------- Lab 3
def lab3(r):
    report = load_json(LAB3 / "reports" / "metrics.json")
    data, training, ev = report["data"], report["training"], report["evaluation"]
    test = ev["test_metrics"]

    r.h("Lab 3 – Getting Started with Hugging Face Transformers")
    r.h("3.1 Objective", 2)
    r.p("Exercise 1 uses a ready-made sentiment pipeline to tokenize and classify a sentence. Exercise 2 "
        "fine-tunes distilbert-base-uncased for binary sentiment classification on IMDB movie reviews with "
        "the Hugging Face Trainer, and evaluates it against KPI targets. Training ran on a Tesla T4 in Colab.")

    r.h("3.2 Exercise 1 – Sentiment analysis with a pretrained pipeline", 2)
    r.p("The multilingual model tabularisai/multilingual-sentiment-analysis (DistilBERT family, 5 labels "
        "from Very Negative to Very Positive) is used without training, so it can analyse both Vietnamese "
        "and English sentences. The script prints the tokens and the predicted label with its score.")
    r.code(source_of(LAB3 / "src" / "exercise_1" / "sentiment_analysis.py", "analyze"),
           "Code 3.1 – Tokenizing and classifying a sentence (Lab 3/src/exercise_1/sentiment_analysis.py)")
    r.table(["Sentence", "Tokens", "Label", "Score"], [
        ["Hôm qua em tuyệt lắm!", "H, ##ô, ##m, qua, em, tuyệt, l, ##ắm, !", "Very Positive", "0.6411"],
        ["The movie was boring and far too long.", "The, movie, was, bor, ##ing, and, far, too, long, .", "Negative", "0.8546"],
    ], "Exercise 1 results on Colab T4 (source: Lab 3/docs/demo.md)", font_size=9)
    r.p("WordPiece splits rare or accented words into sub-word pieces (marked with ##), which is how the "
        "model handles Vietnamese words that are not in its vocabulary.")

    r.h("3.3 Exercise 2 – Data", 2)
    r.p("The stanfordnlp/imdb dataset has 25,000 training and 25,000 test reviews and no validation split. "
        "After shuffling with seed 42, the group takes 1,000 training and 200 validation reviews from the "
        "original training set (two non-overlapping slices) and 200 test reviews from the original test set. "
        "HTML <br /> tags are replaced by spaces, reviews are tokenized with the DistilBERT tokenizer "
        "(truncation at 256 tokens), and DataCollatorWithPadding pads each batch dynamically.")
    r.table(["Split", "Samples", "Negative", "Positive"],
            [[k.capitalize(), v["samples"], v["negative"], v["positive"]] for k, v in data.items() if "samples" in v],
            "IMDB subsets used in Lab 3 (no duplicate texts between splits)")
    r.code(source_of(LAB3 / "src" / "exercise_2" / "data.py", "clean_text") + "\n\n\n"
           + source_of(LAB3 / "src" / "exercise_2" / "data.py", "split_dataset"),
           "Code 3.2 – Cleaning and splitting the data (Lab 3/src/exercise_2/data.py)")

    r.h("3.4 Exercise 2 – Model", 2)
    r.p("AutoModelForSequenceClassification loads the pretrained DistilBERT encoder (6 Transformer layers, "
        "hidden size 768) and adds a new classification head: Linear 768→768, ReLU, Dropout 0.2 and Linear "
        f"768→2. All {report['model']['parameters']['total']:,} parameters are fine-tuned; mixed precision "
        "(FP16) is used on the GPU.")
    r.figure(LAB3 / "reports" / "figures" / "architecture.png", "DistilBERT fine-tuning architecture used in Lab 3")

    r.h("3.5 Exercise 2 – Training setup", 2)
    r.table(["Setting", "Value"], [
        ["Framework / optimizer", "Hugging Face Trainer / AdamW (default)"],
        ["Learning rate / scheduler", "2e-5, linear decay, no warm-up"],
        ["Batch size / max epochs", "16 / 5"],
        ["Weight decay / gradient clipping", "0.01 / max_grad_norm 1.0"],
        ["Model selection", "Best validation accuracy (load_best_model_at_end)"],
        ["Early stopping", "Patience 2 evaluations, threshold 0.01"],
        ["Smoke test", "2 real batches of 16: logits (16, 2), finite loss, non-zero classifier gradient"],
    ], "Lab 3 training configuration", widths=[5.5, 9.5])
    r.code(source_of(LAB3 / "src" / "exercise_2" / "training.py", "build_training_args"),
           "Code 3.3 – Training arguments (Lab 3/src/exercise_2/training.py)")

    r.h("3.6 Exercise 2 – Results", 2)
    r.table(["Epoch", "Train loss", "Val loss", "Val acc", "Val F1", "Val macro F1", "Time (s)"],
            [[e["epoch"], f"{e['train_loss']:.4f}", f"{e['val_loss']:.4f}", f"{e['val_accuracy']:.4f}",
              f"{e['val_f1']:.4f}", f"{e['val_macro_f1']:.4f}", f"{e['train_seconds']:.2f}"]
             for e in training["epochs"]],
            "Training log of the DistilBERT fine-tuning")
    r.figure(LAB3 / "reports" / "figures" / "loss_curve.png", "Training and validation loss of Lab 3", 13)
    r.p(f"Training ran {training['epochs_run']} of {training['max_epochs']} epochs and stopped early. The best "
        "validation accuracy up to epoch 2 was 0.885; epoch 3 fell to 0.850 and epoch 4 rose only 0.005 to "
        "0.890, below the 0.01 threshold, so two evaluations without sufficient improvement ended training. "
        "From epoch 3 the training loss keeps falling while the validation loss stays above its epoch-2 "
        "minimum, a sign of beginning overfitting on only 1,000 reviews. The best checkpoint (by accuracy) "
        "is epoch 4; best_val_loss is epoch 2.")
    r.table(["Accuracy", "95% CI", "Precision", "Recall", "F1", "Macro F1", "Loss"],
            [[f"{test['accuracy']:.4f}", f"±{ev['accuracy_ci95_half_width'] * 100:.2f} pts", f"{test['precision']:.4f}",
              f"{test['recall']:.4f}", f"{test['f1']:.4f}", f"{test['macro_f1']:.4f}", f"{test['loss']:.4f}"]],
            f"Test results of the best checkpoint on {ev['test_samples']} reviews")
    r.figure(LAB3 / "reports" / "figures" / "confusion_matrix.png", "Confusion matrix of Lab 3 on 200 test reviews", 10)
    cm = ev["confusion_matrix"]["rows_true_columns_pred"]
    r.p(f"The model misclassifies {cm[0][1] + cm[1][0]} of 200 reviews: {cm[0][1]} negative reviews predicted "
        f"positive and {cm[1][0]} positive reviews predicted negative, so errors are balanced between the two "
        "classes. Although the test accuracy of 87.0% meets the 85% target, its 95% confidence interval "
        "(82.3%–91.7%) partly falls below 85%; 200 test reviews are not enough to prove the true accuracy "
        "is at least 85%.")
    english = ["Validation accuracy", "Test accuracy", "Test macro F1", "Training time (s/epoch)",
               "Inference latency (ms/sample)", "Peak VRAM (GB)", "Peak RAM (GB)"]
    r.table(["KPI", "Measured", "Target", "Result"],
            [[name, f"{k['value']:.4f}" if k["value"] < 1 else f"{k['value']:.2f}",
              ("≥ " if i < 3 else "≤ ") + str(k["target"]), "Pass" if k["status"] == "Đạt" else k["status"]]
             for i, (name, k) in enumerate(zip(english, ev["kpi"]))],
            f"Lab 3 KPI check on Tesla T4 (latency p95: {ev['latency_ms']['p95']:.2f} ms)")

    r.h("3.7 Exercise 2 – Demo", 2)
    r.p("The demo loads the best checkpoint and classifies three new sentences. Both sentences with a clear "
        "sentiment are classified correctly with more than 98% confidence. The neutral sentence has no correct "
        "answer for a two-class model, yet the model still answers NEGATIVE with 91.48% confidence: a high "
        "confidence does not make a prediction trustworthy for inputs outside the two trained classes.")
    r.figure(LAB3 / "reports" / "figures" / "demo_predictions.png", "Demo predictions of the fine-tuned model")


# ---------------------------------------------------------------- tổng kết
def summary(r):
    lab1 = load_json(LAB1 / "outputs" / "run_004" / "performance.json")
    lab2 = load_json(LAB2 / "reports" / "metrics.json")["evaluation"]
    lab3 = load_json(LAB3 / "reports" / "metrics.json")
    r.h("Summary and Conclusion")
    r.table(["", "Lab 1", "Lab 2", "Lab 3"], [
        ["Task", "Clothing images, 10 classes", "Natural images, 10 classes", "Movie reviews, 2 classes"],
        ["Dataset (train/val/test)", "FashionMNIST 54,000/6,000/10,000", "CIFAR-10 22,500/2,500/5,000", "IMDB 1,000/200/200"],
        ["Model", "MLP [512, 512]", "DenseNet121 (frozen) + head", "DistilBERT (fully fine-tuned)"],
        ["Trainable / total parameters", "669,706 / 669,706", "10,250 / 6,964,106",
         f"{lab3['model']['parameters']['trainable']:,} / {lab3['model']['parameters']['total']:,}"],
        ["Selected run", "run_004 (Adam, lr 0.001)", "densenet121", "best (epoch 4)"],
        ["Test accuracy", pct(lab1["accuracy"]["test_accuracy"]), pct(lab2["test_metrics"]["accuracy"]),
         pct(lab3["evaluation"]["test_metrics"]["accuracy"])],
        ["Hardware", "RTX 5060 Laptop GPU", "Tesla T4 (Colab)", "Tesla T4 (Colab)"],
    ], "Overview of the three labs", font_size=9.5)
    r.bullets([
        "All three pipelines follow the same spec → smoke test → full run → verification workflow, select the "
        "final checkpoint by validation and touch the test set only once.",
        "Lab 1 shows that the optimizer and learning rate matter more than network width for a simple MLP: "
        "Adam and a larger SGD learning rate gave the largest gains.",
        "Lab 2 shows that a frozen ImageNet backbone with a 10,250-parameter head already reaches 87.70% on "
        "CIFAR-10, and that a richer feature extractor (DenseNet121) beats ResNet18 at a higher time cost.",
        "Lab 3 shows that fine-tuning a pretrained Transformer on only 1,000 reviews reaches 87.0% test accuracy "
        "in under 7 seconds per epoch, while the small test set limits how precisely this can be stated.",
        "All KPIs defined for Lab 2 and Lab 3 are met. Every comparison uses a single seed, which is the main "
        "limitation; repeating runs with several seeds would make the conclusions stronger.",
    ])


def main():
    members = load_json(ROOT / "report_members.json")
    r = Report()
    cover(r, members)
    contents(r)
    introduction(r)
    for part in (lab1, lab2, lab3):
        r.page_break()
        part(r)
    r.page_break()
    summary(r)
    r.doc.save(OUTPUT)
    print(f"Đã lưu {OUTPUT.name}: {r.figure_no} hình, {r.table_no} bảng")


if __name__ == "__main__":
    main()
