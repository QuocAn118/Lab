# Lab 3 — báo cáo thực nghiệm

Mode: **full**; thiết bị: NVIDIA GeForce RTX 5060 Laptop GPU.
Smoke/quick không thay thế nghiệm thu full. Test không dùng chọn checkpoint.

| Chỉ số test | Giá trị |
| --- | ---: |
| test_loss | 0.268590 |
| test_model_preparation_time | 0.001000 |
| test_accuracy | 0.909400 |
| test_precision | 0.925643 |
| test_recall | 0.890320 |
| test_f1_binary | 0.907638 |
| test_f1_macro | 0.909367 |
| test_runtime | 34.846000 |
| test_samples_per_second | 717.443000 |
| test_steps_per_second | 44.855000 |

| Tiêu chí | Kết quả |
| --- | --- |
| test_accuracy_ge_0.85 | True |
| test_macro_f1_ge_0.85 | True |
| validation_accuracy_ge_0.85 | True |
| latency_mean_le_25ms | True |
| gpu_peak_le_4GiB | True |
| host_observed_rss_le_6GiB | True |
| T4_epoch_le_180s | N/A: device is not Colab T4 |

## Epoch

| Epoch | Val loss | Val accuracy | Macro F1 | Wall seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 0.238003 | 0.9096 | 0.9096 | 113.51 |
| 2.00 | 0.257909 | 0.9142 | 0.9142 | 112.51 |
| 3.00 | 0.340006 | 0.9132 | 0.9132 | 112.97 |

![Loss](loss_curve.png)

![Confusion matrix](confusion_matrix.png)

Chi tiết số đo, phân lớp, latency, RAM/GPU và cấu hình: [metrics.json](metrics.json).
Nguồn/hash từng artifact: [artifacts.md](artifacts.md).

## Nguồn và phạm vi

- Đặc tả: `docs/08_implementation.md`, `docs/05_evaluation.md`, `docs/11_AI_Usage.md` (tính từ Lab 3/).
- Dữ liệu trực tiếp: `metrics.json`, `epoch_history.json`, `trainer_history.json` cùng run.
- Sinh bằng `lab3.py::render_report`; không sao chép số từ run khác.
