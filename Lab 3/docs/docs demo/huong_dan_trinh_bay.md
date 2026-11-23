# Hướng dẫn đọc tài liệu và trình bày Lab 3

## 0. Thông tin tài liệu

| Trường | Nội dung |
| --- | --- |
| Name | Hướng dẫn đọc tài liệu và trình bày Lab 3 |
| Created date | Chưa xác nhận |
| Created by | HoangDang (Nguyễn Hoàng Đăng) |
| Ghi nhận Git đầu tiên | 2026-11-06T22:10:18+07:00 ; HoangDang ; 77cd208 |
| Last updated | 2026-11-20T21:10:10+07:00 |
| Updated by | OpenAI Codex (mở rộng hướng dẫn trình bày theo code hiện có) |
| Phạm vi | Kịch bản trình bày codebase, nguồn/đích, cách chạy và bằng chứng; giữ riêng kết quả lịch sử |

**Dùng cho buổi trình bày ngày 2026-11-21:** đọc mục 8–10 để nắm bản đồ repo và luồng xử lý; mục 11–13 để giải thích code; mục 14 để chạy; mục 15–17 để tập trình bày và trả lời câu hỏi. Mục 1–7 giữ phần hướng dẫn notebook đã có.

## 1. Thứ tự đọc

Đọc các file 01–07 để hiểu và trình bày bài. Các file 08–12 dùng để tra cứu cách triển khai, tiến độ và nguồn. Tiền tố số tạo thứ tự hiển thị khi sắp xếp theo tên trong Explorer.

| Thứ tự | File hiện tại | Tên cũ | Nội dung cần nắm |
| --- | --- | --- | --- |
| Mở đầu | [Hướng dẫn trình bày](huong_dan_trinh_bay.md) | File mới | Cách đọc docs và giải thích notebook |
| 01 | [Tổng quan](../01_lab_3_description.md) | `lab_3_description.md` | Bài toán, hai bài thực hành, phạm vi |
| 02 | [Dữ liệu](../02_data.md) | `data.md` | IMDB, nhãn, train/validation/test, token hóa |
| 03 | [Mô hình](../03_model.md) | `model.md` | Model cảm xúc có sẵn và DistilBERT hai lớp |
| 04 | [Huấn luyện](../04_training.md) | `training.md` | Learning rate, batch, epochs, optimizer, early stopping |
| 05 | [Đánh giá](../05_evaluation.md) | `evaluation.md` | Ý nghĩa các chỉ số và file kết quả |
| 06 | [Kết quả kiểm chứng](../06_verification.md) | `verification.md` | Kết quả thực tế và giới hạn |
| 07 | [Demo](../07_demo.md) | `demo.md` | Nạp model đã lưu để dự đoán câu mới |
| 08 | [Thiết kế triển khai](../08_implementation.md) | `implementation.md` | Quyết định kỹ thuật, khác biệt notebook/CLI |
| 09 | [Tiến độ](../09_plan_progress_status.md) | `plan_progress_status.md` | Công việc và nhật ký |
| 10 | [Nguồn kỹ thuật](../10_sources.md) | `sources.md` | Tài liệu API, model và dataset |
| 11 | [Khai báo AI](../11_AI_Usage.md) | `AI_Usage.md` | Quy tắc khai nguồn và phạm vi hỗ trợ AI |
| 12 | [Truy vết](../12_traceability.md) | `traceability.md` | Yêu cầu tương ứng với code và phép kiểm tra |

Tên cũ trong bảng chỉ dùng đối chiếu các bản lưu lịch sử. Artifact và snapshot trong `outputs/` được giữ nguyên, kể cả đường dẫn tài liệu tại thời điểm tạo run.

## 2. Mở đầu phần trình bày

Lab 3 thực hiện phân tích cảm xúc văn bản bằng Transformers. Exercise 1 dùng một model đã huấn luyện sẵn để dự đoán cảm xúc. Exercise 2 fine-tune DistilBERT trên các đánh giá phim tiếng Anh của IMDB để phân loại NEGATIVE hoặc POSITIVE, sau đó đánh giá trên tập test riêng.

Notebook có tám ô code: một ô Exercise 1 và bảy ô cho Exercise 2. Nội dung chính giữ các bước dữ liệu, model, Trainer và đánh giá; phần ghi thời gian/lưu model/vẽ loss được chuyển sang `notebook_helpers.py`. Chương trình `lab3.py` cung cấp thêm CLI, benchmark và quản lý artifact; phạm vi của nó rộng hơn phần trình bày trong notebook.

## 3. Giải thích Exercise 1

Ô đầu nạp pipeline `tabularisai/multilingual-sentiment-analysis`, hiển thị token và trả nhãn cảm xúc cùng score cho câu mẫu. Token là đơn vị văn bản mà tokenizer tạo ra. Score là điểm xác suất model gán cho nhãn dự đoán; một câu mẫu không chứng minh độ chính xác của toàn bộ model. Bài này thực hiện suy luận bằng trọng số có sẵn.

## 4. Giải thích bảy bước Exercise 2

| Bước | Code làm gì? | Giải thích khi trình bày |
| --- | --- | --- |
| 1. Chuẩn bị thư viện | Import thư viện, đặt seed 42 và kiểm tra CUDA | Chuẩn bị công cụ xử lý dữ liệu, model và huấn luyện. Seed giúp tái lập; không bảo đảm mọi phần cứng cho kết quả giống hệt. |
| 2. Tải dữ liệu | Chia 25.000 train gốc thành 20.000 train, 5.000 validation; giữ 25.000 test | Train dùng cập nhật trọng số; validation dùng chọn model và theo dõi huấn luyện; test dùng đánh giá cuối. Chia phân tầng để giữ tỷ lệ nhãn. |
| 3. Tải model/tokenizer | Nạp DistilBERT hai lớp và tokenizer tương ứng; chọn TRAIN hay checkpoint có sẵn | Dùng kiến thức ngôn ngữ đã học trước. Khi TRAIN=True, mô hình được fine-tune cho phân loại cảm xúc; khi TRAIN=False, dùng trọng số đã huấn luyện. |
| 4. Tokenize | Chuyển văn bản thành token IDs, cắt tối đa 256 token và pad động theo batch | Model nhận dữ liệu số. Padding giúp các câu trong cùng batch có chiều dài tương thích. |
| 5. Cấu hình | Đặt learning rate 2e-5, batch 16, tối đa 3 epochs, AdamW, weight decay .01 | Learning rate điều chỉnh mức cập nhật; batch là số mẫu mỗi lượt; epoch là một lượt qua tập train. CUDA dùng FP16. |
| 6. Huấn luyện | Định nghĩa metrics, tạo Trainer, chạy train nếu bật TRAIN, lưu best | Trainer tính loss, gradient và cập nhật trọng số. Validation chọn model theo accuracy. File training_time.json ghi tổng thời lượng và thời gian từng epoch/checkpoint. Early stopping có patience 2 và ngưỡng cải thiện .01, tức 1 điểm phần trăm. |
| 7. Đánh giá | Dự đoán tập test, tính metrics, vẽ confusion matrix/loss và demo | Báo chất lượng trên dữ liệu độc lập. Sau đó nạp checkpoint để dự đoán hai câu mới. |

## 5. Giải thích kết quả

Lần full training đã ghi nhận test accuracy 91.012%: dự đoán đúng 22.753 trên 25.000 mẫu. Macro F1 khoảng .9101 là trung bình F1 của hai lớp. Confusion matrix cho biết số mẫu đúng và số mẫu bị nhầm theo từng nhãn.

Train loss giảm nhưng validation loss tăng từ epoch 1 đến 3 là dấu hiệu overfitting. Model best trong run full được chọn theo validation accuracy, nên có thể khác model đạt validation loss nhỏ nhất. Không dùng test để chọn epoch.

Khi notebook hiển thị chế độ nạp model đã huấn luyện, lần Run All đó chỉ đánh giá lại checkpoint. Biểu đồ loss lấy từ lịch sử full đã lưu; không mô tả lần chạy đó là một lượt full training mới. Cấu hình early stopping không đồng nghĩa đã dừng sớm: run full đã chạy đủ ba epochs.

## 6. Mở bằng chứng khi trình bày

- [Kết quả đã ghi nhận](../06_verification.md): chỉ số, cách đo và giới hạn.
- [Report riêng](../../report/README.md): chọn lượt chạy, mở log, cấu hình, thời gian, metrics và từng file dự đoán; nguồn/hash nằm trong manifest của lượt đó.
- [Thời gian run cũ](../../outputs/full/training_time.json) và [nguồn khôi phục](../../outputs/full/timing_sources.md): 334.46 giây tổng; 113.11, 111.24, 109.95 giây theo epoch. Đây là số từ báo cáo, không phải log timestamp gốc.
- [Notebook](../../Lab_3%20%281%29.ipynb): kết quả test, confusion matrix và demo được tính lại.
- [Cấu hình train](../04_training.md): giải thích tham số và cách ghi thời gian.

Mỗi lượt train mới có thư mục riêng, training_time.json ở run, checkpoint và best. Khi chỉ nạp model để đánh giá, đọc file thời gian sẵn có; không tính thời gian đánh giá thành thời gian train. Nếu thiếu log loss cũ, notebook báo rõ và bỏ qua việc vẽ lại. Không lấy ngày sửa file làm thời điểm huấn luyện.

## 7. Vị trí tài liệu sau sắp xếp

Hướng dẫn này giải thích bộ chính 01–12, dù nằm trong thư mục docs demo. Bảy file data.md, model.md, training.md, evaluation.md, demo.md, lab_3_description.md và plan_progress_status.md cùng thư mục là bản Quốc An tham khảo; xem README của thư mục để phân biệt. Chỉ dùng checkpoint có trọng số tại outputs/imported-thanhbinh-40acced/full khi outputs/full thiếu trọng số. Không tự train khi TRAIN=False và không có checkpoint.

## 8. Bản đồ toàn bộ Lab 3

Không cần đọc từng dòng mọi snapshot. Cần xác định được mỗi nhóm file phục vụ việc gì, thuộc pipeline nào, nhận gì và tạo gì. Các đường dẫn trong bảng tính từ `Lab 3/`.

| File / thư mục | Vai trò và cách giải thích |
| --- | --- |
| `README.md` | Điểm bắt đầu: bản chính, môi trường, checkpoint đang dùng, lệnh kiểm tra và giới hạn. |
| `AGENTS.md` | Quy tắc bảo trì và truy nguồn khi sửa repo; không tham gia tính toán model. |
| `docs/01_`–`docs/12_` | Đặc tả và bằng chứng của bản chính; xem bảng mục 1. Docs mô tả yêu cầu, code thực thi, report chứng minh phần đã chạy. |
| `Lab_3 (1).ipynb` | Notebook chính, tám ô code; luồng thực hành cần mở trước khi giải thích chi tiết. |
| `notebook_helpers.py` | Tiện ích notebook: chọn checkpoint, đo thời gian, train/lưu model, đánh giá/vẽ hình, demo và nối report. |
| `reporting.py` | Ghi report theo thao tác, chụp source, ghi log và kiểm hash. Không huấn luyện model. |
| `lab3.py` | CLI bổ sung của bản chính: `infer`, `train`, `demo`, `audit`; quản lý run, năm checkpoint, benchmark và provenance. |
| `outputs/` | Sản phẩm model và artifact theo run của bản chính; có cả run lịch sử, smoke và metadata chưa đủ trọng số. Không phải mọi thư mục đều nạp được model. |
| `outputs/imported-thanhbinh-40acced/` | Snapshot nhập có ánh xạ `IMPORT.json`; chứa bộ checkpoint full đang nạp. Tên nhánh không xác định tác giả. |
| `report/` — số ít | Báo cáo theo từng thao tác của bản chính: cấu hình, log, metrics, hình, nguồn/hash. Trọng số nằm ở outputs. |
| `test.py` | Test cơ chế CLI bằng dữ liệu/model nhỏ: split, metrics, early stopping, checkpoint, bảo vệ output, nguồn/hash. Model ngẫu nhiên trong test không phải model bàn giao. |
| `test_reporting.py` | Test tiện ích notebook và report: nạp checkpoint, thời gian, lỗi/ngắt, log, snapshot, phát hiện thay đổi bằng hash. |
| `src/exercise_1/`, `src/exercise_2/` | Pipeline Quốc An tham khảo, tách dữ liệu/model/train/evaluation/demo thành module; khác đường chạy notebook chính. |
| `configs/exercise_2.yaml` | Cấu hình pipeline Quốc An: 1.000/200/200, tối đa 5 epochs; không điều khiển notebook chính hoặc `lab3.py`. |
| `checkpoints/` | Model/tokenizer lịch sử của pipeline Quốc An; không lấy làm checkpoint full 20.000 mẫu train của bản chính. |
| `reports/` — số nhiều | Báo cáo Quốc An, chủ yếu `metrics.json` và `figures/`; khác `report/` số ít. |
| `tests/test_exercise_2.py` | Test logic pipeline Quốc An: chia tập, metrics, chọn model, config, điều kiện bảo vệ phiên. |
| `tests/test_smoke.py` | Smoke với pretrained model/dataset thật của pipeline Quốc An; cần cache hoặc mạng. |
| `notebooks/Lab_3_colab.ipynb` | Điều phối các module src trên Colab; chứa output T4 lịch sử. |
| `notebooks/Lab_3_quocan.ipynb` | Notebook kế thừa để tham khảo, không phải notebook chính hoặc notebook điều phối có số liệu T4. |
| `docs/docs demo/` | Hướng dẫn này giải thích bản chính; README và bảy tài liệu không đánh số còn lại giải thích bản Quốc An. |
| `requirements.txt` | Phiên bản dependency cần cài cho môi trường chính. |
| `requirements-lock.txt` | Bản freeze môi trường đã kiểm chứng; tra phiên bản cụ thể khi cần tái lập. |
| `requirements_quocan.txt` | Danh sách dependency nhập của Quốc An; không dùng để thay âm thầm môi trường chính. |
| `.gitattributes` | Quản lý trọng số bằng Git LFS, giữ byte bằng chứng trong report/outputs. |
| `.gitignore` | Bỏ qua môi trường, cache và phần lớn trọng số sinh mới; có ngoại lệ cho snapshot đã chọn. |
| `.venv/`, `__pycache__/`, `.pytest_cache/` | Môi trường và cache cục bộ, không phải thuật toán hay kết quả học máy. |

Ba luồng cần phân biệt khi mở code:

| Luồng | Điểm vào | Cấu hình | Sản phẩm chính |
| --- | --- | --- | --- |
| Notebook chính | `Lab_3 (1).ipynb` | Các biến và TrainingArguments trong notebook | Train mới: `outputs/simple-training/<run>/best`; infer/train/evaluate: `report/<run>/` |
| CLI bản chính | `lab3.py main()` | `RunConfig`, `--mode`, `--output` | `outputs/<run>/`, `report/<run>/` |
| Quốc An tham khảo | `python -m exercise_2.<module>` hoặc notebook Colab | `configs/exercise_2.yaml`, có thể truyền `--config` | `checkpoints_dir`, `reports_dir` trong YAML |

**Quan hệ gọi code thực tế:** notebook → notebook_helpers → reporting và API Hugging Face; CLI lab3 → reporting và API Hugging Face. Notebook chính không import hoặc chạy `lab3.py`, cũng không gọi `src/exercise_2/training.py`.

## 9. Nguồn ở đâu, đích ở đâu?

### 9.1. Luồng dữ liệu và model của bản chính

```mermaid
flowchart TD
    A[Hugging Face: stanfordnlp/imdb] --> B[Train gốc 25.000]
    A --> C[Test gốc 25.000]
    B --> D[Train 20.000]
    B --> E[Validation 5.000]
    D --> F[Tokenizer: IDs và attention mask]
    G[DistilBERT pretrained + head hai lớp] --> H[Fine-tune khi TRAIN=True]
    F --> H
    E --> I[Đánh giá validation sau epoch]
    H --> I
    I --> J[Chọn và lưu best theo validation accuracy]
    K[Checkpoint full có sẵn khi TRAIN=False] --> L[Nạp model]
    J --> L
    C --> M[Tokenize và đánh giá test]
    L --> M
    M --> N[Metrics, dự đoán, confusion matrix, report]
    L --> O[Câu mới → nhãn và score]
```

Validation cũng được tokenize bằng cùng tokenizer. Nó chỉ đo chất lượng để chọn model/dừng sớm, không dùng cập nhật gradient. Test không đi vào vòng chọn checkpoint.

| Thành phần | Nguồn | Đích / nơi đọc |
| --- | --- | --- |
| Dữ liệu thô | `load_dataset('stanfordnlp/imdb', ...)` từ Hugging Face; [dataset card](https://huggingface.co/datasets/stanfordnlp/imdb) dẫn nguồn Large Movie Review Dataset, Maas và cộng sự, 2011 | Cache của thư viện và đối tượng Dataset trong RAM; repo không bắt buộc có thư mục data chứa IMDB. |
| Model ban đầu của Exercise 2 | [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | Cache Hugging Face → model PyTorch; thêm head hai lớp khi train mới. |
| Model Exercise 1 | [tabularisai/multilingual-sentiment-analysis](https://huggingface.co/tabularisai/multilingual-sentiment-analysis) | Cache → pipeline → token/nhãn/score và report inference. Không truyền model này sang Exercise 2. |
| Split dữ liệu | Train/test gốc; train gốc chia phân tầng với seed 42 | DatasetDict train/validation/test; CLI còn ghi kích thước, class counts, index hash/fingerprint trong `run_config.json`. |
| Đầu vào model | Text → tokenizer → input_ids và attention_mask | Tensor trong batch, kèm labels khi train/eval. |
| Trọng số sau train notebook | Trainer cập nhật backbone và head | `outputs/simple-training/<run>/best/` cùng checkpoint theo epoch. |
| Model dùng demo hiện tại | `outputs/imported-thanhbinh-40acced/full/checkpoints/best/` | Nạp local → nhãn và score; nguồn nhập tra IMPORT.json. |
| Kết quả test notebook | `trainer.predict(tokenized['test'])` | `report/evaluate-<run>/metrics.json`, `predictions.csv`, `confusion_matrix.json/.png`, `demo.json`. |
| Loss curve khi không train | Lịch sử cũ cạnh checkpoint, nếu còn | `loss_history.json` ghi nguồn; `loss_curve.png` vẽ lại từ lịch sử đó. Không phải loss của lần evaluate mới. |
| Thời gian full cũ | Báo cáo lịch sử, nguồn phục hồi riêng | `outputs/full/training_time.json`, `timing_sources.md`; không gán sang timestamp train mới. |

Cache mặc định của Hugging Face thường dưới thư mục người dùng `.cache/huggingface`; đường dẫn có thể thay bằng biến môi trường. Cache tải về, thư mục run và checkpoint là ba khái niệm riêng.

### 9.2. File trong một checkpoint

| File | Ý nghĩa |
| --- | --- |
| `model.safetensors` | Tensor trọng số đã học; không phải code Python. |
| `config.json` | Kiến trúc, kích thước, ánh xạ nhãn và cấu hình model. Có config mà thiếu trọng số chưa đủ để nạp model đã train. |
| `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `special_tokens_map.json` nếu có | Quy tắc và từ vựng biến text thành đúng token IDs; dùng cùng checkpoint. |
| `training_time.json` nếu có | Metadata thời gian; không chứa kiến thức đã học và không thay cho trọng số. |

Git có thể chỉ lưu pointer LFS rất nhỏ. `git lfs pull` lấy file nhị phân; `available_checkpoint` bỏ qua pointer chưa tải. Không coi file ẩn `.venv` hoặc cache là nguồn tác giả model.

### 9.3. Nguồn yêu cầu, code và tác giả

- Nguồn yêu cầu/phương pháp: docs 01–05, 07; lựa chọn triển khai bổ sung: docs 08.
- Nguồn API, dataset, pretrained model: docs 10 và model/dataset card chính thức. Đây là phần được kế thừa từ bên ngoài.
- Nguồn hỗ trợ AI và đóng góp: docs 11; yêu cầu → code → kiểm tra: docs 12 và header `Sources:` đầu file/ô code.
- Nguồn tích hợp nhánh: `BRANCH_SYNC_2026-11-11.md` ở repo gốc; nguồn snapshot: `outputs/imported-thanhbinh-40acced/IMPORT.json`.
- README snapshot ghi commit gốc `40accede964160fdafc0bff30741ae6e7b979058`, tác giả/committer HoangDang. Không suy tác giả là Thanh Bình từ tên thư mục. Giữ riêng tác giả nguồn, người tích hợp và thời điểm kiểm chứng.
- Nguồn của một lần chạy: cấu hình thực, source_snapshot, manifest, log và metrics trong đúng report; ngày sửa file Windows không xác định ngày train.

## 10. Giải thích một mẫu đi qua model

Với câu `The movie was boring and disappointing.`, tokenizer tách thành token/subword, thêm token đặc biệt và đổi sang ID trong vocabulary. Token không nhất thiết là một từ hoàn chỉnh.

1. `input_ids` có shape `[B, L]`, là các ID nguyên. `attention_mask` cùng shape đánh dấu token thật và padding; labels có shape `[B]`.
2. `L` tối đa 256 gồm token đặc biệt. `DataCollatorWithPadding` pad đến câu dài nhất trong batch; review vượt giới hạn bị cắt nên có thể mất thông tin.
3. DistilBERT tạo biểu diễn theo ngữ cảnh: mỗi token chú ý tới các token khác qua self-attention. Backbone có 6 tầng encoder, hidden size 768, 12 attention heads mỗi tầng.
4. Head phân loại lấy biểu diễn token đầu tiên → Linear 768→768 → ReLU → Dropout 0.2 → Linear 768→2. Đầu ra là logits `[B, 2]`.
5. Khi train, model tính cross entropy từ logits và labels; Trainer chạy backward, clipping gradient và optimizer AdamW cập nhật cả backbone lẫn head. Kiến trúc giữ nguyên, giá trị trọng số thay đổi.
6. Khi đánh giá, `argmax(logits)` chọn ID nhãn. Khi demo, softmax chuyển logits thành score và chọn nhãn điểm cao nhất. Không cần softmax trước cross entropy hoặc trước argmax.

`uncased` là xử lý không phân biệt chữ hoa/thường. Base model đã học biểu diễn tiếng Anh; head hai lớp mới cần học tác vụ IMDB. Khi `TRAIN=False`, cả backbone và head được nạp từ checkpoint đã fine-tune.

Score 0,99 là điểm model gán cho nhãn của câu đang xét; không có nghĩa model đúng 99% trên mọi dữ liệu. Accuracy 91,012% là phép đo trên 25.000 mẫu test cụ thể. Model IMDB hai lớp không có nhãn NEUTRAL và không được chứng minh hoạt động tốt với tiếng Việt.

## 11. Khi cô mở notebook: giải thích từng dòng quan trọng

Đọc theo biến được tạo rồi dùng ở bước sau: `data` → `tokenizer/model` → `tokenized/collator` → `args` → `trainer` → `result`.

| Ô | Điểm cần chỉ trực tiếp trong code | Câu giải thích |
| --- | --- | --- |
| Exercise 1 | ROOT, sys.path, `infer_and_report(text)` | ROOT hỗ trợ mở từ repo gốc hoặc Lab 3; sys.path cho phép import tiện ích local. Hàm nạp model đa ngôn ngữ có sẵn, tokenize, suy luận và lưu report. Không train. |
| Step 1 | Import, MODEL_NAME, `set_seed(42)`, CUDA | datasets tải/quản lý dữ liệu; transformers cung cấp tokenizer/model/Trainer; torch tính tensor/GPU; sklearn tính metrics và chia tập. Seed để giảm khác biệt ngẫu nhiên. |
| Step 2 | `load_dataset`, `np.arange`, `train_test_split`, `stratify`, `select` | Chia theo index train gốc; phân tầng giữ tỷ lệ nhãn. Train 20.000, validation 5.000; test gốc 25.000 giữ riêng. |
| Step 3 | `TRAIN=False`, CHECKPOINT, OUTPUT, hai lệnh from_pretrained | False nạp model/tokenizer local; True nạp backbone pretrained và head hai lớp để train mới. OUTPUT là nơi ghi run mới, không phải đường dẫn model cũ. |
| Step 4 | `tokenize(batch)`, `map(..., batched=True)`, `remove_columns=['text']`, collator | Tokenize nhiều mẫu mỗi lượt; bỏ text khỏi dữ liệu đưa vào Trainer, giữ label. Padding diễn ra khi tạo batch. |
| Step 5 | TrainingArguments | Cấu hình cách train/validate/save; khai báo args chưa chạy train. `report_to='none'` tắt tích hợp dashboard ngoài, report local vẫn do reporting.py ghi. |
| Step 6 | `compute_metrics`, Trainer, callback, `if TRAIN` | Argmax logits rồi so với labels; Trainer nối các thành phần. Chỉ khi TRAIN=True mới gọi train_and_save; False vẫn tạo Trainer để predict. |
| Step 7 | `evaluate_and_report(...)` | Predict test bằng trainer, ghi kết quả/biểu đồ, đọc loss history nếu có; demo nạp lại model/tokenizer từ CHECKPOINT trên đĩa. |

Các tham số cần giải thích được bằng lời:

| Tham số | Giá trị | Tác dụng |
| --- | --- | --- |
| `learning_rate` | 2e-5 = 0,00002 | Mức cập nhật trọng số, phù hợp fine-tune nhẹ so với train từ đầu. |
| batch | 16 mỗi thiết bị | Số mẫu xử lý mỗi batch; ảnh hưởng bộ nhớ và số bước optimizer. |
| epochs | Tối đa 3 | Một epoch đi qua tập train một lần. Với 20.000 mẫu, batch 16, một thiết bị và không tích lũy gradient: 1.250 steps/epoch, 3.750 steps cho 3 epochs. |
| `weight_decay` | 0.01 | Regularization trong AdamW để hạn chế trọng số tăng quá mức; không bảo đảm loại overfitting. |
| `max_grad_norm` | 1.0 | Giới hạn norm gradient trước cập nhật. |
| `fp16` | Khi CUDA có sẵn | Mixed precision; CPU không bật cờ này. |
| `eval_strategy`, `save_strategy` | epoch | Đánh giá validation và lưu sau mỗi epoch. |
| `metric_for_best_model` | accuracy | Chọn best bằng validation accuracy; không dùng test accuracy. |
| `load_best_model_at_end` | True | Cuối train nạp lại checkpoint tốt nhất theo metric đã chọn. |
| `save_total_limit` | 2 | Giới hạn checkpoint theo epoch Trainer giữ lại; thư mục best được export riêng. |
| early stopping | patience 2, threshold .01 | Hai lần đánh giá liên tiếp không cải thiện đủ ngưỡng accuracy thì có thể dừng; .01 là 1 điểm phần trăm. |

Không khẳng định early stopping đã rút ngắn lượt full cũ: bằng chứng ghi đủ 3 epochs. Accuracy cao nhất và loss thấp nhất có thể ở hai epoch khác nhau.

## 12. Khi cô mở các file hỗ trợ và CLI

### 12.1. notebook_helpers.py

| Hàm / lớp | Nhận gì, làm gì, trả hoặc ghi gì |
| --- | --- |
| `available_checkpoint(root)` | Tìm config + trọng số thật ở hai đường dẫn ưu tiên; trả Path hoặc báo lỗi thiếu model/LFS. Không tự train. |
| `save_training_time(path, values)` | Ghi JSON thời gian kèm nguồn Markdown. |
| `TrainingTime` | Callback nhận sự kiện train/epoch/log/evaluate/save; đo wall-clock, ghi timing ở checkpoint và sự kiện vào report. |
| `trainer_config(...)` | Trích tham số thực, model config, device, kích thước/fingerprint dataset để lưu cấu hình. |
| `train_and_save(...)` | Tạo run riêng bằng timestamp, gắn callback, gọi trainer.train, ghi timing cả khi lỗi/ngắt, export best và tokenizer; trả đường dẫn best. Không có bước test trong hàm này. |
| `show_training_time(checkpoint)` | Đọc timing đi kèm nếu có; thiếu thì thông báo, không tự tạo thời gian lịch sử. |
| `plot_loss(...)` | Khi train lấy log hiện tại; khi evaluate đọc trainer_state hoặc trainer_history cạnh checkpoint. Thiếu thì bỏ vẽ và báo rõ. |
| `infer_and_report(text)` | Kiểm chuỗi không rỗng, nạp model Exercise 1, ghi token/prediction và report inference. |
| `evaluate_and_report(...)` | Predict test, metrics, CSV, confusion matrix, loss curve nếu có, nạp checkpoint demo; trả PredictionOutput. |

### 12.2. reporting.py

`with RunReport(...) as report:` mở phạm vi ghi báo cáo. Mỗi thao tác có thư mục mới. `_Tee` vừa chuyển nội dung ra console vừa ghi log; logger Python được ghi riêng. Khi thoát khối, báo cáo ghi trạng thái; nếu lỗi/ngắt thì có thông tin lỗi và phục hồi luồng console, không giả định thao tác đã hoàn tất.

| Nhóm hàm | Trách nhiệm |
| --- | --- |
| `now`, `file_hash`, `json_value` | Timestamp, SHA-256, chuyển giá trị numpy/Path sang JSON. |
| `RunReport.path`, `write_text`, `write_json`, `copy`, `event` | Ghi nội dung/sự kiện; chặn đường dẫn ra ngoài run; copy bằng chứng không ghi đè file có sẵn. |
| `snapshot_sources`, `environment` | Lưu bản code/đặc tả liên quan và phiên bản môi trường. Đây không phải bản sao toàn bộ repo hoặc trọng số. |
| `__enter__`, `__exit__`, `seal` | Bắt đầu/kết thúc capture, ghi summary và manifest. |
| `collect_output` | Thu kết quả CLI vào report, ghi nguồn file được sao chép. |
| `verify_report` | Đối chiếu file với kích thước/hash trong manifest; không chứng minh thuật toán đúng hoặc model đạt KPI. |

Notebook capture theo thao tác: phần chuẩn bị dữ liệu/model của Exercise 2 nằm trước khối train/evaluate nên không được gọi là log toàn bộ phiên notebook.

### 12.3. lab3.py

Mở `main()` trước để thấy bốn subcommands, sau đó tìm tên hàm bằng Ctrl+F. Không cần đọc từ dòng import tới cuối.

| Nhóm / hàm | Trách nhiệm |
| --- | --- |
| Hằng ROOT, BASE_MODEL, INFERENCE_MODEL, DATASET, DEMO_TEXTS | Đường dẫn gốc file, hai model riêng, dataset và câu demo mặc định. |
| `RunConfig` | Cấu hình bản chính; mặc định full. Nó không đọc YAML của Quốc An. |
| `stratified_indices`, `prepare_data` | Chọn mẫu theo mode, chia train/validation, giữ test, tokenize; trả raw/encoded và thông tin split. |
| `compute_metrics` | Accuracy, precision/recall/binary F1 cho lớp positive, macro F1 cho cả hai lớp. |
| `StopPolicy.observe` | Theo dõi accuracy/loss tốt nhất và số lần cải thiện chưa đủ ngưỡng; từ chối metric không hữu hạn. |
| `CheckpointCallback` | Lưu các mốc, ghi lịch sử validation, kiểm loss/gradient hữu hạn, lấy mẫu RAM và thời gian. |
| `validate_texts`, `infer_pretrained` | Từ chối text rỗng; Exercise 1 nạp model đa ngôn ngữ và ghi revision thực. |
| `load_demo` | Nạp model/tokenizer local, eval mode và inference_mode, softmax → nhãn/score; không dùng model còn nằm trong RAM từ train. |
| `measure_latency` | Warm-up 3 lần, đo 20 lần tokenize + forward, đồng bộ CUDA; báo mean/p50/p95. Không so GPU khác như cùng một benchmark. |
| `plot_results`, `render_report`, `environment` | Vẽ hình, báo cáo Markdown và thông tin môi trường. |
| `utc_now`, `sha256`, `write_json`, `fresh_directory` | Timestamp UTC, hash, JSON có nguồn; output phải mới/rỗng để giữ run cũ. |
| `record_provenance`, `verify_artifacts` | Lưu nguồn/hash/snapshot của output, kiểm lại artifact theo manifest. |
| `audit_sources` | Kiểm header nguồn, tham chiếu Markdown và nguồn trong notebook; không chạy train hoặc đo accuracy. |
| `Tee`, `main` | Điều phối CLI và nối console/run.log/report. |

Đường đi của `train_run`:

1. Seed, thiết bị, phiên bản/revision model và dataset; nạp tokenizer, chuẩn bị split và model; lưu run_config.
2. Tạo callback, TrainingArguments, collator và Trainer. Smoke đặt `max_steps=2`; các mode khác dùng số epochs.
3. Gọi train, luôn ghi thời gian đã thực chạy trong finally; kiểm có validation và gradient hữu hạn khác 0.
4. Lưu final_epoch; copy best_val_acc thành best; ghi chính sách checkpoint và log.
5. Giải phóng phần optimizer/model cũ, nạp lại best từ đĩa; đánh giá validation/test và đo latency/resources.
6. Ghi dự đoán test, metrics, demo, hình/report và provenance qua luồng CLI. Chọn checkpoint đã kết thúc trước khi đọc test metric.

Năm tên checkpoint CLI: `final_epoch` là model cuối; `best_val_loss` có validation loss thấp nhất; `best_val_acc` có validation accuracy cao nhất; `best_val_pause` là model tại lần validation cuối kèm cờ early_stopped; `best` là bản sao best_val_acc. `best_val_pause` tồn tại không có nghĩa đã dừng sớm. Checkpoint CLI phục vụ suy luận, không cam kết đủ optimizer state để resume train.

## 13. Khi cô mở src, configs, checkpoints hoặc reports

Giới thiệu đây là bản Quốc An tham khảo rồi mới giải thích. Cùng bài sentiment nhưng khác cấu hình, cách chia mẫu, chỗ lưu và số liệu.

| File | Luồng xử lý |
| --- | --- |
| `src/exercise_1/sentiment_analysis.py` | `main` nhận --text → validate_text → analyze nạp tokenizer/pipeline → in sentence/token/label/score. |
| `src/exercise_2/common.py` | Đọc YAML qua --config, giải đường dẫn từ Lab 3, đọc/cập nhật từng section reports/metrics.json, khoảng tin cậy accuracy và peak RAM. |
| `src/exercise_2/data.py` | load_splits tải IMDB; split_dataset shuffle seed 42 rồi lấy các đoạn index, không chia phân tầng như bản chính. clean_text thay `<br />`; tokenize_dataset tokenize và bỏ cột text. main ghi kích thước/nhãn/trùng text. |
| `src/exercise_2/model.py` | Nạp tokenizer/backbone + head hai lớp, đếm tổng tham số/trainable, ghi report model. |
| `src/exercise_2/training.py` | Đọc config, chặn checkpoint/report training đã có, nạp train/val; callback lưu các mốc và lịch sử; Trainer + early stopping; best copy từ best_val_acc; ghi section training. |
| `src/exercise_2/evaluation.py` | Nạp best, lấy test, predict, tính metric/CI/confusion matrix, đo latency/VRAM/RAM, đối chiếu KPI, vẽ hình và ghi section evaluation. Chặn section evaluation đã có. |
| `src/exercise_2/demo.py` | Nạp best, chạy ba câu gồm câu trung tính chỉ quan sát; ghi section demo và chặn ghi lại section đã có. |
| `configs/exercise_2.yaml` | Chứa model_name, data, training, paths, kpi; mọi bước phải dùng cùng config phiên. |
| `notebooks/Lab_3_colab.ipynb` | Gọi các module bằng lệnh Python rồi đọc reports; logic chính ở src. Dừng kiểm tra nếu subprocess báo lỗi vì `!python` lịch sử không bảo đảm notebook tự dừng. |

Khác biệt nhỏ cũng cần nói đúng: `training.is_better` bản Quốc An ưu tiên accuracy, nếu hòa chọn loss thấp hơn; `StopPolicy` của CLI bản chính chỉ cập nhật checkpoint accuracy khi accuracy tăng và giữ mốc sớm hơn khi hòa. Không nói mọi bản có chính sách chọn checkpoint giống hệt.

Báo cáo T4 lịch sử của Quốc An: 1.000 train / 200 validation / 200 test, tối đa 5 epochs, đã chạy 4 epochs; test accuracy 87%, macro F1 khoảng 0,86967. Bản chính full có accuracy 91,012% trên 25.000 test. Không dùng hai con số này để kết luận hơn kém thuật toán vì khác lượng dữ liệu và điều kiện thử nghiệm.

## 14. Chạy thế nào khi trình bày?

### 14.1. Môi trường và thư mục chạy

Các lệnh dưới đây chạy trong PowerShell **tại repo gốc Lab**, nơi có thư mục Lab 1, Lab 2, Lab 3. Đường dẫn có khoảng trắng phải đặt trong nháy. Dùng trực tiếp Python của Lab 3 để tránh chọn nhầm môi trường.

```powershell
# Sources: Lab 3/README.md; Lab 3/docs/08_implementation.md
$env:PYTHONUTF8='1'
& 'Lab 3/.venv/Scripts/python.exe' --version
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' --help
```

Nếu chưa có .venv, cài theo README Lab 3; không cài lại môi trường ngay giữa buổi demo đã chuẩn bị. Kiểm tra trọng số LFS trước buổi học; chỉ cần tải khi clone/pull còn thiếu file nhị phân:

```powershell
# Sources: Lab 3/README.md; Lab 3/docs/03_model.md
git lfs pull
```

### 14.2. Demo ngắn: nạp model full đã có và dự đoán hai câu

Lệnh này không tải dataset và không train. Nó nạp model/tokenizer local; report mới được tạo và in ra console.

```powershell
# Sources: Lab 3/docs/07_demo.md; Lab 3/docs/03_model.md
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' demo --checkpoint 'Lab 3/outputs/imported-thanhbinh-40acced/full/checkpoints/best' --text 'I loved this movie. The acting was great!' --text 'The movie was boring and disappointing.'
```

Sau khi chạy, mở đường dẫn `Report:` vừa in → `demo.json`, `config.json`, `run.json`. Đây là bằng chứng dự đoán mới; không có test accuracy mới vì không chạy test.

Exercise 1 đa ngôn ngữ qua CLI, cần mạng để truy vấn revision Hub và model tải sẵn hoặc tải được:

```powershell
# Sources: Lab 3/docs/03_model.md; Lab 3/docs/07_demo.md
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' infer --text 'Bộ phim này rất hay!'
```

### 14.3. Demo notebook và huấn luyện mới

Mở `Lab 3/Lab_3 (1).ipynb`, chọn kernel `Lab 3/.venv/Scripts/python.exe` hoặc Python (Lab 3). Giữ `TRAIN=False` tại Step 3 rồi Run All để thực hiện Exercise 1 và đánh giá lại toàn bộ test. Chuẩn bị dataset/model cache hoặc mạng trước đó. Run All vẫn tải/chuẩn bị dữ liệu và predict 25.000 test nên lâu hơn demo hai câu.

Để thực sự fine-tune trong notebook: đặt TRAIN=True và chạy Exercise 2 từ Step 1; Step 6 tạo run mới, Step 7 đánh giá. Chỉ đổi thành True không đủ nếu không chạy lại các ô tạo model/tokenizer/Trainer. Không cần chỉnh notebook chỉ để xem kết quả cũ.

CLI train bản chính, chọn **một** lệnh phù hợp:

```powershell
# Sources: Lab 3/docs/08_implementation.md; Lab 3/docs/04_training.md
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' train --mode smoke
```

Smoke: 32/16/16, hai optimizer steps, kiểm train/save/reload; không trình bày score smoke là chất lượng model full. CLI truy vấn model/dataset revision nên cần kết nối Hub. `quick` dùng 1.000/200/200; full dùng 20.000/5.000/25.000:

```powershell
# Sources: Lab 3/docs/08_implementation.md; Lab 3/docs/04_training.md
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' train --mode full
```

Không dùng đường dẫn output cũ; mặc định CLI tự tạo tên run theo thời gian. Có thể truyền --output trỏ tới thư mục mới/rỗng. Full dùng tài nguyên/thời gian của máy hiện tại; 334,46 giây là số lịch sử, không phải cam kết thời gian lần mới.

### 14.4. Kiểm tra nguồn, report và tests

```powershell
# Sources: Lab 3/README.md; Lab 3/docs/06_verification.md
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' audit
& 'Lab 3/.venv/Scripts/python.exe' 'Lab 3/lab3.py' audit --report 'Lab 3/report/evaluate-20261112-204226-805293'
$env:PYTHONPATH=(Resolve-Path 'Lab 3/src').Path
& 'Lab 3/.venv/Scripts/python.exe' -m pytest 'Lab 3/test.py' 'Lab 3/test_reporting.py' 'Lab 3/tests' -q --basetemp 'Lab 3/.venv/pytest-presentation-temp'
```

Audit nguồn và report hash không thay phép đánh giá model. Tests dùng cả model nhỏ và smoke thật, nên cache/mạng là điều kiện của test pretrained. Thư mục --basetemp dành riêng cho pytest, không đặt vào outputs/report.

### 14.5. Cách chạy bản Quốc An nếu được yêu cầu

Các bước mới cần **bản sao YAML có cả checkpoints_dir và reports_dir mới**; giữ nguyên cấu hình/artifact lịch sử. Tạo bản sao, đổi hai đường dẫn, rồi gán `$configPhien` bằng đường dẫn file đó. Đặt PYTHONPATH từ repo gốc như mục 14.4; chạy các module bằng Python Lab 3:

```powershell
# Sources: Lab 3/docs/docs demo/README.md; Lab 3/docs/08_implementation.md
# Chỉ chạy sau khi $configPhien trỏ tới YAML phiên mới đã chuẩn bị.
& 'Lab 3/.venv/Scripts/python.exe' -m exercise_2.data --config $configPhien
& 'Lab 3/.venv/Scripts/python.exe' -m exercise_2.model --config $configPhien
& 'Lab 3/.venv/Scripts/python.exe' -m exercise_2.training --config $configPhien
& 'Lab 3/.venv/Scripts/python.exe' -m exercise_2.evaluation --config $configPhien
& 'Lab 3/.venv/Scripts/python.exe' -m exercise_2.demo --config $configPhien
```

Kiểm tra exit code sau từng lệnh, lỗi thì dừng; không chạy cả khối rồi xem report cũ như kết quả mới. Config mặc định đã có artifact nên train/evaluation/demo có thể chủ động từ chối để bảo vệ dữ liệu. Không xóa artifact để vượt qua kiểm tra này.

## 15. Kịch bản mở codebase khoảng 15–20 phút

| Thời gian dự kiến | Mở gì | Nội dung trình bày |
| --- | --- | --- |
| 0–2 phút | README, docs/01 | Mục tiêu: Exercise 1 dùng model đa ngôn ngữ; Exercise 2 fine-tune DistilBERT phân loại review phim tiếng Anh hai lớp. Giới thiệu bản chính và bản tham khảo. |
| 2–4 phút | Explorer, bảng mục 8–9 | Chỉ nhóm docs, notebook, helper, CLI, outputs/report; chỉ ra src/configs/checkpoints/reports là pipeline riêng. Nêu nguồn và đích. |
| 4–10 phút | Notebook từ Exercise 1 tới Step 7 | Giải thích biến và dữ liệu qua tám ô, cấu hình train, lựa chọn validation và test độc lập. Nêu TRAIN=False là chế độ dùng model có sẵn. |
| 10–13 phút | notebook_helpers, reporting, lab3 main/train_run | Tách tiện ích khỏi bài học, ghi timing/report, CLI có quản lý năm checkpoint và benchmark. |
| 13–16 phút | metrics, confusion matrix, loss history và config đúng report | Accuracy 91,012% trên 25.000 test; best theo validation accuracy; nhận xét overfitting; phân biệt lịch sử train và evaluate. |
| 16–18 phút | Terminal → lệnh demo mục 14.2 → demo.json mới | Cho hai câu mới, nạp local, giải thích nhãn/score và nơi lưu. |
| 18–20 phút | docs/10–12, src nếu được hỏi | Chỉ nguồn thư viện/model/dataset, AI usage, truy vết, bản tham khảo và giới hạn. |

Lời mở đầu mẫu:

> Lab 3 giải quyết bài toán phân tích cảm xúc bằng Transformers. Phần đầu sử dụng một model đa ngôn ngữ có sẵn để suy luận. Phần hai fine-tune DistilBERT trên IMDB để phân loại review phim tiếng Anh thành positive hoặc negative. Em sẽ đi từ yêu cầu, nguồn dữ liệu và model, qua các bước xử lý trong notebook, tới checkpoint, kết quả đánh giá và demo nạp model từ đĩa.

Khi mở file bất kỳ, trình bày theo bốn câu: **file phục vụ việc gì → nhận đầu vào nào → xử lý chính ra sao → trả/lưu kết quả ở đâu**. Với file lịch sử, thêm nguồn và thời điểm của bằng chứng.

Nếu chỉ có 5–7 phút: README → notebook Step 2–7 → metrics/confusion matrix đã lưu → demo local → docs/10–12. Đây là rút gọn thời lượng trình bày; phần giải thích đầy đủ vẫn nằm trong hướng dẫn.

## 16. Đọc kết quả và trả lời câu hỏi thường gặp

### 16.1. Kết quả bản chính phải giải thích được

Mở `report/evaluate-20261112-204226-805293/metrics.json`, `confusion_matrix.json` và config cùng thư mục. Đây là **đánh giá lại ngày 2026-11-12**, dùng checkpoint full cũ đã được nhập, không phải train mới hôm đó.

| Nhãn thật / dự đoán | NEGATIVE | POSITIVE |
| --- | ---: | ---: |
| NEGATIVE | 11.431 | 1.069 |
| POSITIVE | 1.178 | 11.322 |

Hàng là nhãn thật, cột là dự đoán. Số đúng = 11.431 + 11.322 = 22.753; accuracy = 22.753 / 25.000 = 0,91012 = 91,012%. Với POSITIVE là lớp dương: precision = 11.322/(11.322+1.069) ≈ 0,91373; recall = 11.322/(11.322+1.178) = 0,90576; binary F1 ≈ 0,90973. Macro F1 ≈ 0,910118 là trung bình F1 hai lớp, khác binary F1.

Loss curve: train loss giảm và validation loss tăng là dấu hiệu overfitting. Model vẫn được chọn theo validation accuracy; loss còn phản ánh mức độ tự tin khi dự đoán, nên loss và accuracy không bắt buộc tốt lên cùng nhau. Không chỉnh lại kết quả hoặc chọn epoch bằng test.

### 16.2. Câu hỏi ôn tập

| Câu hỏi | Ý trả lời cần nắm |
| --- | --- |
| Tại sao dùng pretrained model? | Kế thừa biểu diễn ngôn ngữ đã học, rồi fine-tune tác vụ với dữ liệu có nhãn; không train toàn bộ từ số 0. |
| Exercise 1 và 2 dùng cùng model không? | Không. Exercise 1 là model đa ngôn ngữ năm lớp có sẵn; Exercise 2 là DistilBERT tiếng Anh fine-tuned hai lớp. |
| Tại sao không dùng toàn bộ 25.000 train để cập nhật trọng số? | Giữ 5.000 mẫu validation để chọn checkpoint/early stopping; test giữ độc lập. |
| Có loại hết review trùng nội dung không? | Không khẳng định. Bản chính tách theo split/index; không chứng minh đã loại trùng ngữ nghĩa của dataset gốc. |
| Tại sao 256 chứ không phải 512? | Đây là cấu hình bài đã chốt, giảm lượng tính toán/bộ nhớ; đổi lại review dài bị cắt. 512 là giới hạn vị trí kiến trúc, không phải độ dài đang chạy. |
| Padding và truncation khác gì? | Truncation cắt câu quá giới hạn; padding thêm token đệm cho các mẫu trong cùng batch có chiều dài tương thích. |
| Trainer làm gì? | Điều phối DataLoader/collator, forward/loss/backward/optimizer, validation, logging và save; thuật toán model ở thư viện transformers/PyTorch. |
| Có đóng băng backbone không? | Bản chính không đặt freeze; fine-tune cả backbone và head. |
| Tại sao có nhiều best? | Tiêu chí khác nhau: accuracy cao nhất, loss thấp nhất, model cuối; best phục vụ demo là best theo validation accuracy. |
| Có early stopping thì đã dừng sớm chưa? | Không nhất thiết; full lịch sử chạy đủ 3 epochs. Ngưỡng 0,01 là 1 điểm phần trăm, không phải 0,01%. |
| TRAIN=False có gọi trainer.train không? | Không. Tạo Trainer để predict, đọc timing/loss cũ nếu có; không tính evaluate thành train. |
| Vì sao không có log thời gian ở checkpoint nhập? | Snapshot đó thiếu file timing; số 334,46 giây được phục hồi từ báo cáo và ghi nguồn riêng, timestamp gốc chưa có. |
| Score 99% có phải accuracy 99%? | Không. Score của một câu và accuracy đo trên cả tập test là hai đại lượng khác nhau; score cũng không bảo đảm xác suất đúng đã được hiệu chuẩn. |
| Model có nhận tiếng Việt hoặc nhãn trung tính không? | Exercise 1 model card có tiếng Việt và NEUTRAL; model IMDB tiếng Anh hai lớp không có NEUTRAL, chưa có đánh giá chứng minh chất lượng tiếng Việt. |
| Vì sao demo cần nạp lại từ đĩa? | Kiểm chứng model/tokenizer đã lưu dùng được, không phụ thuộc trạng thái train còn trong RAM. |
| Vì sao report và reports cùng tồn tại? | Hai pipeline nhập có quy ước riêng; report số ít của bản chính, reports số nhiều của Quốc An. |
| 87% và 91,012% số nào dùng để báo cáo? | Dùng theo đúng pipeline và kích thước test; bản chính dùng 91,012%/25.000 test; Quốc An 87%/200 test chỉ giới thiệu riêng. |
| Audit PASS có chứng minh model tốt không? | Không. Nó kiểm nguồn hoặc tính toàn vẹn file; chất lượng phải có test metrics đúng run, tests kiểm cơ chế lại là phạm vi khác. |
| Ai viết code, có AI không? | Trình bày đúng docs/11 và lịch sử tích hợp; có pretrained/library bên ngoài, code kế thừa và hỗ trợ AI được khai báo. Không quy mọi thành phần cho một cá nhân. |
| Tái lập giống hệt không? | Có seed/config/revision/hash để hỗ trợ tái lập; phần cứng, phiên bản, phép toán GPU vẫn có thể gây chênh lệch. |
| Hạn chế còn gì? | Miền review phim tiếng Anh, chỉ hai nhãn, cắt 256 token; dấu hiệu overfitting; giới hạn timing lịch sử và chưa có benchmark T4 mới cho bản chính. |

## 17. Chuẩn bị trước buổi trình bày

1. Mở đúng workspace Lab và kiểm kernel Lab 3. Ghim README, notebook chính, notebook_helpers, lab3.py, reporting.py, docs/10–12 và metrics/confusion matrix của report full.
2. Mở được config/tokenizer/trọng số checkpoint nhập; chạy demo hai câu mục 14.2, ghi nhớ đường dẫn report vừa tạo. Chuẩn bị file ảnh/metrics lịch sử để vẫn giải thích được khi mạng chậm.
3. Nếu định Run All, chạy thử trước buổi học với TRAIN=False để chuẩn bị cache và ước lượng thời gian trên máy sẽ dùng. Không sửa hoặc xóa output cũ để khiến chúng trông như kết quả mới.
4. Tập nói luồng nguồn → biến đổi → model → checkpoint → test → report bằng lời trong một phút, sau đó tập tám ô notebook và bốn câu giải thích mỗi file.
5. Tự trả lời bảng mục 16 mà không nhìn tài liệu. Khi thiếu bằng chứng, nêu rõ phần chưa đo/kiểm, mở nguồn liên quan thay vì suy từ tên nhánh hoặc file timestamp.

### Kiểm tra mới trong lúc chuẩn bị hướng dẫn ngày 2026-11-20

Đã chạy lệnh demo mục 14.2 trên Python 3.12.10, torch 2.9.1+cu128, transformers 4.57.1, datasets 4.3.0, CUDA khả dụng và NVIDIA GeForce RTX 5060 Laptop GPU. Hai câu lần lượt trả POSITIVE (score khoảng 0,99677) và NEGATIVE (khoảng 0,99738).

Bằng chứng: [report demo mới](../../report/cli-demo-20261120-210357-510204/summary.md), [kết quả từng câu](../../report/cli-demo-20261120-210357-510204/demo.json). Đây chỉ là suy luận mới bằng checkpoint local, không tạo test accuracy hoặc số thời gian train mới. Các xác nhận Run All/full/T4 ở mục trước vẫn thuộc đúng lần chạy lịch sử đã dẫn nguồn.

Kiểm tra cùng ngày: **46 tests passed** trong 18,01 giây bằng lệnh pytest mục 14.4; audit nguồn **41 file/8 ô code PASS**; manifest report demo mới **21 file PASS**; **55 liên kết nội bộ** trong bốn tài liệu sửa tồn tại, code fences cân bằng; `git diff --check` không báo lỗi whitespace. Pytest có bốn cảnh báo: thứ tự checkpoint chuyển sang số thay vì mtime và backend ảnh Agg không tương tác. Đây không phải lỗi test; việc hiển thị tương tác trong notebook chưa được kiểm lại trong lần này. Không chạy lại Run All, đánh giá đủ 25.000 test, full training hoặc Colab T4 ngày 2026-11-20.

## Nguồn và phạm vi

- [08_implementation.md §6–7](../08_implementation.md): cấu trúc notebook và thứ tự tài liệu đã chốt.
- [02_data.md](../02_data.md), [03_model.md](../03_model.md), [04_training.md](../04_training.md), [05_evaluation.md](../05_evaluation.md): giải thích dữ liệu và phương pháp.
- [06_verification.md](../06_verification.md) và [nguồn thời gian](../../outputs/full/timing_sources.md): kết quả đã ghi nhận, giới hạn và phân biệt train với nạp checkpoint.
- [11_AI_Usage.md](../11_AI_Usage.md): quy tắc khai nguồn. Hướng dẫn này tổng hợp cách trình bày, dựa trên phạm vi và đặc tả hiện có.
- [08_implementation.md §12](../08_implementation.md): yêu cầu mở rộng hướng dẫn ngày 2026-11-20. Đối chiếu trực tiếp notebook chính, lab3.py, notebook_helpers.py, reporting.py, src/, config và report hiện có; không sửa thuật toán hoặc artifact đã kết thúc.
- [12_traceability.md](../12_traceability.md), [README bản Quốc An](README.md), [README report](../../report/README.md), [README snapshot](../../outputs/imported-thanhbinh-40acced/README.md): bản đồ file, nguồn tích hợp và giới hạn từng pipeline.
- [Metrics full đánh giá lại](../../report/evaluate-20261112-204226-805293/metrics.json), [confusion matrix](../../report/evaluate-20261112-204226-805293/confusion_matrix.json), [kết quả Quốc An](../../reports/metrics.json): số liệu đã lưu, không sinh lại trong phần hướng dẫn.
- Model/dataset card chính thức dẫn tại mục 9, đối chiếu ngày 2026-11-20; thông tin nguồn bên ngoài không thay kết quả đo của repo. Phân bổ thời gian trình bày và câu hỏi ôn tập là gợi ý biên soạn, không phải tiêu chí nghiệm thu mới.
