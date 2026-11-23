# Quy tắc dùng AI và truy nguồn — Lab 3

## 0. Thông tin tài liệu

| Trường | Nội dung |
| --- | --- |
| Name | Quy tắc dùng AI và truy nguồn — Lab 3 |
| Created date | Chưa xác nhận |
| Created by | HoangDang (Nguyễn Hoàng Đăng) |
| Ghi nhận Git đầu tiên | 2026-11-06T21:05:06+07:00 ; HoangDang ; d108ed4 |
| Last updated | 2026-11-20T21:48:30+07:00 |
| Updated by | OpenAI Codex (khai báo hỗ trợ hướng dẫn trình bày codebase) |
| Phạm vi | Tài liệu đang dùng; phân biệt đặc tả, code hiện có và kiểm chứng runtime |

## 1. Nguồn gốc quy tắc

Yêu cầu dự án được ghi nhận ngày 2026-11-06: hoàn thiện Lab 3 và bảo đảm mọi file có hỗ trợ AI đều truy được về đặc tả Markdown. Phạm vi triển khai dựa trên các tài liệu hiện có trong `docs/`. Nguồn gốc tác giả của các tài liệu kế thừa chưa được xác minh độc lập.

## 2. Quy tắc bắt buộc

1. Chốt yêu cầu trong Markdown trước khi sinh code. Không lấy code AI làm chứng cứ rằng yêu cầu đã đạt.
2. File code, requirements và ignore có dòng `Sources:` trỏ đến `.md` tồn tại. Notebook có nguồn ở ô đầu, từng ô code và metadata.
3. Tài liệu Markdown có mục **Nguồn và phạm vi**. Phân biệt đặc tả kế thừa, quyết định triển khai bổ sung và tài liệu chính thức tại `10_sources.md`; không trình bày lựa chọn bổ sung như yêu cầu gốc khi chưa có căn cứ.
4. `12_traceability.md` nối mã yêu cầu → mục đặc tả → file/hàm → phép kiểm tra. Không dùng một dòng nguồn chung để che các chức năng ngoài đặc tả.
5. File thực nghiệm phải có nguồn Markdown đi kèm. Pipeline đầy đủ dùng `artifacts.md` và `provenance.json` để ghi đường dẫn, SHA-256, nguồn, lệnh và cấu hình. Notebook rút gọn dùng `SOURCES.md` tại thư mục run để khai phạm vi và nguồn cho toàn bộ artifact thư viện lưu bên dưới. Không chèn comment làm hỏng định dạng model. Các manifest của run đã có vẫn được giữ làm bằng chứng lịch sử.
6. Chỉ ghi số đo thu được từ lần chạy tương ứng; tách smoke/quick/full. Không dùng số mẫu, output notebook cũ hay metric train làm kết quả test.
7. Các thư viện cài trong `.venv` và cache tải từ bên thứ ba không phải file AI sáng tác; không sửa nội dung của chúng. Chúng bị loại khỏi gói bàn giao, phiên bản được ghi lại để tái lập.
8. Không cam kết đạt Accuracy/F1 hoặc tốc độ trước khi đo. Báo cả tiêu chí không đạt và giới hạn phần cứng.
9. Sử dụng văn phong kỹ thuật trung lập trong tài liệu bàn giao: mô tả phạm vi, phương pháp, nguồn và kết quả; tránh cách xưng hô cá nhân và diễn giải bối cảnh trao đổi.
10. Report mới ở `report/<run>/` dùng `SOURCES.md`, `source_snapshot/` và `manifest.json` cho nguồn/hash từng file. Giữ nguyên byte log được nhập từ output cũ; ghi nguồn gốc và phần thiếu. Không tạo log hoặc thời điểm thực nghiệm chưa có bằng chứng. `reporting.py` và tích hợp report được bổ sung với hỗ trợ OpenAI Codex ngày 2026-11-07; xem `08_implementation.md` §9.

## 3. Phạm vi đóng góp được ghi nhận

| Thành phần / vai trò | Công việc | Phạm vi xác nhận |
| --- | --- | --- |
| Chủ dự án | Xác lập phạm vi hoàn thiện và yêu cầu truy nguồn qua Markdown | Yêu cầu dự án ghi nhận ngày 2026-11-06 |
| HoangDang | Người tạo và người cập nhật model fine-tuned IMDB | Xác nhận tên cho cả hai vai trò ngày 2026-11-07; không áp dụng cho pretrained model bên ngoài |
| OpenAI Codex | Đọc đặc tả, đối chiếu tài liệu chính thức, bổ sung code, notebook, kiểm thử, truy nguồn và báo cáo | Lần triển khai ngày 2026-11-06 |
| HoangDang, hỗ trợ OpenAI Codex | Tích hợp lịch sử nhánh QuocAn, xử lý conflict, giữ bản hiện hành và ghi nguồn bản nhập; không sinh lại thuật toán hoặc kết quả thực nghiệm | Ngày 2026-11-11; tác giả và thời điểm commit gốc, kiểm tra và giới hạn trong `../../BRANCH_SYNC_2026-11-11.md` |
| Tác giả notebook/tài liệu cũ | Code và output có trước lần triển khai | Chưa xác nhận tác giả và môi trường chạy |
| HoangDang, hỗ trợ OpenAI Codex | Nhập snapshot local ThanhBinh vào thư mục riêng, chuyển trọng số sang Git LFS và ghi ánh xạ nguồn | Ngày 2026-11-11; nguồn gốc và thời gian trong `outputs/imported-thanhbinh-40acced/IMPORT.json`; không chạy lại huấn luyện |
| HoangDang, hỗ trợ OpenAI Codex | Chuẩn hóa README, bảng thông tin, đường dẫn và cách phân biệt đặc tả/bản nhập/kết quả lịch sử | Ngày 2026-11-11; danh sách file, thời gian và kiểm tra trong nhật ký đồng bộ tại gốc repo; không sinh thêm code hoặc số đo thực nghiệm |

Người thực hiện chịu trách nhiệm rà soát mã nguồn, kiểm chứng kết quả và công bố phạm vi hỗ trợ AI. Ghi nhận quyền tác giả và đóng góp theo bằng chứng, không quy toàn bộ mã nguồn cho một cá nhân khi chưa được xác nhận.


## Bổ sung 2026-11-12

| Ngày | Công cụ | Phần hỗ trợ | Prompt chính | Review |
| --- | --- | --- | --- | --- |
| 2026-11-12 | Claude Code (Claude Opus 5.5), theo yêu cầu HoangDang | Kiểm lại ba lab, cập nhật số test, sửa link/đặc tả cũ/header nguồn, chuyển khai báo công cụ về file này và bỏ byline công cụ khỏi tài liệu khác | Rà soát và hoàn thiện | HoangDang duyệt; test và kiểm tra nguồn chạy lại đều đạt |

Byline công cụ trong các tài liệu khác của lab đã được bỏ; file này và lịch sử Git là nơi ghi công cụ.

### Khai báo của bản nhánh QuocAn (chuyển từ `plan_progress_status.md`)

| Công cụ | Mục đích | AI hỗ trợ | Đóng góp của sinh viên |
| :--- | :--- | :--- | :--- |
| Claude Code (Claude Opus 5.5) | Rà soát, thiết kế, viết code và tài liệu | Đối chiếu đặc tả; đề xuất cấu trúc thư mục; viết `src/`, `tests/`, notebook mới; cập nhật `docs/` | Làm notebook ban đầu; cung cấp đề bài; chọn số mẫu; quyết định phạm vi, cấu trúc và các điểm sửa đặc tả; chạy trên Colab. Phần khác: chưa xác nhận |

## Bổ sung ngày 2026-11-14

OpenAI Codex thực hiện chuẩn hóa theo yêu cầu hoàn thiện tài liệu của chủ dự án. Bộ 01–12 được xác nhận là bản chính; giữ vị trí notebook và docs demo đã được sắp xếp, sửa liên kết, cấu hình mô tả, checkpoint, bảng truy vết và ghi nhận kiểm chứng. Phần code chỉ cập nhật đường dẫn nguồn/notebook và kiểm thử tương ứng, không thay thuật toán hoặc tham số. Không sửa output notebook, snapshot hay trọng số lịch sử; không tạo số đo train/eval mới. Người thực hiện cập nhật: OpenAI Codex; chưa ghi nhận chủ dự án duyệt kết quả cuối. Phạm vi và yêu cầu tại 08_implementation.md mục 11.

## Bổ sung ngày 2026-11-20

Theo yêu cầu chuẩn bị trình bày toàn bộ Lab 3 ngày 2026-11-21, OpenAI Codex đọc code/tài liệu/report hiện có và mở rộng `docs/docs demo/huong_dan_trinh_bay.md`: bản đồ codebase, nguồn/đích, giải thích notebook và các module, lệnh chạy, kịch bản và câu hỏi ôn tập. Phạm vi được ghi trước tại `08_implementation.md` §12, ánh xạ tại `12_traceability.md`. Tác giả tài liệu nguồn giữ nguyên; người cập nhật phần hướng dẫn là OpenAI Codex. Chưa ghi nhận người dùng duyệt kết quả cuối.

Đã chạy demo hai câu bằng checkpoint full local trên môi trường hiện có; report mới `report/cli-demo-20261120-210357-510204/` lưu bằng chứng inference và snapshot tại thời điểm chạy. Không sửa code, notebook, trọng số hoặc artifact lịch sử; không train full hoặc đánh giá lại toàn bộ test trong phép demo này. Việc mở rộng hướng dẫn không chứng nhận lại toàn bộ pipeline.

Kiểm tra: 46 test đạt; audit nguồn 41 file/8 ô code PASS; report demo mới có 21 file khớp manifest; 55 liên kết nội bộ trong bốn tài liệu sửa hợp lệ, code fences cân bằng và diff không lỗi whitespace. Bốn cảnh báo pytest liên quan mtime và backend ảnh không tương tác; không kiểm lại hiển thị notebook, Run All hoặc Colab T4 trong lần này. Chi tiết/lệnh ở hướng dẫn trình bày mục 14 và 17.

## Yêu cầu tiếp theo ngày 2026-11-20

Chủ dự án yêu cầu chạy full thêm một lần và nhận hai bản Word đầy đủ/tóm gọn. OpenAI Codex hỗ trợ chạy CLI hiện có với output mới và biên soạn hai DOCX từ hướng dẫn Markdown; phạm vi chốt trước khi chạy tại 08_implementation.md §13, truy vết tại 12_traceability.md. Không thay số liệu hoặc artifact lịch sử. Người biên soạn bản Word được ghi riêng với tác giả tài liệu nguồn.

Lượt full mới tại outputs/full-rerun-20261120-2131 hoàn tất 3 epochs/3.750 steps, best epoch 2, test accuracy 90,94%, macro F1 0,9093670054. Audit khớp 48 artifact và 40 file report; demo nạp model mới từ đĩa đạt. Hai DOCX đầy đủ 15 trang và tóm gọn 5 trang đã render, kiểm toàn bộ trang và số liệu; nguồn/hash ở docs/docs demo/word-20261120/SOURCES.md và manifest.json. Renderer dùng Word xuất PDF kết hợp rasterizer packaged khi LibreOffice bundled không có trên Windows. Không sửa code/notebook, không chạy thêm full để chọn score, không chạy lại Run All notebook hoặc Colab T4. Chi tiết tại 06_verification.md §9. Chưa ghi nhận chủ dự án duyệt bản Word cuối.

## Nguồn và phạm vi

- Căn cứ của tài liệu: yêu cầu truy nguồn dự án được ghi nhận tại mục 1; đây là điểm gốc của quy tắc, không sử dụng tham chiếu vòng để chứng minh nguồn gốc.
- Phạm vi dự án: [01_lab_3_description.md](01_lab_3_description.md).
- Tài liệu kỹ thuật ngoài repo: [10_sources.md](10_sources.md).
