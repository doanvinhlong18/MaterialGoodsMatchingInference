# So sánh baseline Engine và baseline + mmBERT

Phép đo đưa cùng query qua Engine BM25 + E5 local + RRF + kiểm tra thuộc tính.
Baseline lấy Top-1 làm gợi ý. Nhánh bổ sung mmBERT nhận nguyên Top-5 Engine đã trả,
chọn một mã hoặc NONE bằng argmax sáu lớp. Mọi query đủ năm ứng viên đều gọi mô hình,
kể cả exact. Không thêm gate hoặc ngưỡng chọn. Thiếu năm ứng viên thì giữ baseline,
không chèn ứng viên giả. Query chỉ truyền tên theo API hiện tại; đơn vị ứng viên giữ nguyên.

## Chấm theo đáp án gốc

- SELECT giữ mã đích gốc. Chỉ chọn đúng ID mới đúng; chọn mã khác hoặc NONE đều sai.
  Nếu mã đích nằm ngoài Top-5, đó vẫn là lỗi toàn luồng và được ghi là retrieval miss.
- NONE chỉ có phạm vi năm ứng viên gốc. Chấm riêng khi mọi ID trong shortlist mới
  đều có nhãn âm trong nhóm gốc. Còn ứng viên chưa có nhãn thì giữ dự đoán, để
  correctness trống và không đưa vào mẫu số. Không dùng nhãn AI bổ sung.
- Tỷ lệ đúng mã trên toàn bộ query SELECT là chỉ số chính. Precision SELECT và
  tỷ lệ trả SELECT là chỉ số phụ. Kết quả NONE không gộp vào bảng chính.
- Xử lý đủ Test500 và Hard240; dev được lưu riêng. Chạy xong không có nghĩa đã đủ
  nhãn để công bố accuracy trên toàn bộ 740 query.

## Tính lại từ lượt đã lưu

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_engine_mmbert.py rescore --source-run reports/engine-mmbert-20261213-paired-v1 --output reports/engine-mmbert-20261213-paired-v2
```

Lệnh kiểm tra hash đầu vào, capture, policy, model/checkpoint, thứ tự ứng viên và
logits/softmax đã lưu trước khi tạo thư mục mới. Không gọi Engine hoặc mô hình.
Đáp án được dựng lại từ dataset, không đọc `target` đã remap trong log v1.
Lượt cũ giữ nguyên; lượt mới ghi hash nguồn và dùng schema `engine-mmbert-paired.v2`.
Nếu dữ liệu/cấu hình không khớp, lệnh dừng; tạo lượt `prepare`/capture/`score` mới
để chạy lại các đầu vào thay đổi. `score --resume` chỉ tiếp tục cùng protocol và code.

Đầu ra gồm `summary.json`, `README.md`, `predictions.jsonl` chi tiết cả dev/test,
`test-query-comparison.csv` có đúng 740 dòng test, `unscored-test-queries.json`
và `verification.json`. Bảng từng query giữ tên, mã đích, Top-5, hai mã được chọn,
đúng/sai, tình trạng gọi mô hình và lý do chưa chấm.

Danh mục 7.679 ứng viên là danh mục tái dựng dùng chung, không phải catalog đầy đủ
theo tenant. Test500 dùng nhãn LLM tạm thời, Hard240 là synthetic. So sánh E5/GTE/mmBERT
trên năm ứng viên gốc trong Track 1 là phép đo khác với phép đo tích hợp này.
