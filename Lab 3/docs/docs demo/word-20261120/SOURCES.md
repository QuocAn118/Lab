# Nguồn và phạm vi

Hai bản Word Lab 3 được biên soạn theo yêu cầu ngày 2026-11-20: hướng dẫn đầy đủ và tóm gọn để trình bày. Người biên soạn bản Word: OpenAI Codex; tác giả tài liệu gốc và nguồn kế thừa giữ theo từng tài liệu, không quy lại quyền tác giả pretrained model hoặc thư viện.

- [Phạm vi xuất Word và chạy full](../../08_implementation.md), mục 13.
- [Hướng dẫn Markdown gốc](../huong_dan_trinh_bay.md).
- [Đặc tả](../../01_lab_3_description.md), [dữ liệu](../../02_data.md), [model](../../03_model.md), [training](../../04_training.md), [evaluation](../../05_evaluation.md), [demo](../../07_demo.md).
- [Nguồn kỹ thuật](../../10_sources.md), [khai báo AI](../../11_AI_Usage.md), [truy vết](../../12_traceability.md).
- Full run mới: `Lab 3/outputs/full-rerun-20261120-2131/`; chỉ đưa số đo khi có bằng chứng đã hoàn tất. Kết quả lịch sử vẫn ghi ngày và đường dẫn riêng.

`manifest.json` ghi SHA-256, kích thước, nguồn Markdown, run kết quả và phạm vi kiểm tra của mỗi DOCX. Ảnh/PDF render chỉ phục vụ kiểm bố cục, không thay kết quả thực nghiệm.

## Kết quả và kiểm tra bàn giao

Full run mới hoàn tất 3 epochs/3.750 steps; best epoch 2, test accuracy 90,94%, macro F1 0,9093670054 trên 25.000 mẫu. [Metrics](../../../outputs/full-rerun-20261120-2131/metrics.json), [report full](../../../report/cli-full-20261120-213138-649624/summary.md), [kiểm chứng](../../06_verification.md) mục 9.

- `Lab_3_huong_dan_day_du.docx`: 15 trang, hướng dẫn đầy đủ dựa trên Markdown gốc, bổ sung kết quả mới và ghi riêng số liệu lịch sử.
- `Lab_3_tom_tat_trinh_bay.docx`: 5 trang, tóm tắt để ôn và trình bày, có lệnh demo checkpoint mới.
- Đã render qua Word PDF read-only và rasterizer của render_docx.py với Poppler bundled; kiểm toàn bộ 20 trang, OOXML và số liệu. Renderer LibreOffice nguyên bản đã thử nhưng thiếu soffice.exe; không dùng LibreOffice cài ngoài.
- 48 artifact của full run và 40 file report khớp hash. Hai câu demo độc lập bằng model mới đã chạy; notebook gốc và Colab T4 chưa chạy lại.
- [Manifest hai DOCX](manifest.json) khai nguồn và hash file bàn giao. Không sửa code, notebook hoặc artifact đã kết thúc.
