# Edge case, vận hành và kiểm thử

## Edge case contract

### Candidate ID trùng

API từ chối toàn request với 422 nếu một group không có năm ID khác nhau. Java nên loại trùng trước khi gọi để tránh một query lỗi làm hỏng batch.

### Candidate text giống nhau nhưng ID khác

Contract cho phép vì ID khác nhau, nhưng model không có thông tin để phân biệt nếu name/unit giống hệt. Java phải phát hiện duplicate semantic identity và đưa về review hoặc áp tie policy; không chọn ngẫu nhiên theo vị trí.

### Candidate đúng bị xếp ngoài Top-5

Đây là retrieval failure. Mở rộng model hoặc tăng confidence không sửa được. Điều tra index freshness, BM25/vector recall, filter tenant/state, attribute penalty và shortlist size trước model.

### Query hoặc candidate quá dài

Mỗi segment bị cắt theo budget riêng, nên candidate cuối vẫn tồn tại nhưng thuộc tính ở cuối chuỗi có thể bị mất. Cần giữ format text ổn định, đưa thuộc tính phân biệt quan trọng lên trước và benchmark truncation trên dữ liệu thực.

### Thiếu unit

Service serialize thành `[missing]`, không phải chuỗi rỗng. Khác biệt này là một phần recipe checkpoint. Không tự thay bằng unit mặc định nếu nghiệp vụ chưa xác minh.

### Unicode và khác biệt hoa thường

Service dùng NFC + casefold + gộp whitespace. Java không nên áp một recipe khác rồi cho rằng text đã tương đương checkpoint. Raw request vẫn có thể gửi Unicode; Python chuẩn hóa đúng một lần trước tokenize.

### Tie logits/probabilities

Argmax Python chọn index đầu tiên có giá trị lớn nhất. Java không nên coi tie là bằng chứng chắc chắn; cần detect margin bằng 0/gần 0 và đưa review nếu policy yêu cầu.

### `NONE` có xác suất cao

Đây là tín hiệu mạnh cho shortlist hiện tại, không phải bằng chứng catalog toàn cục. Ghi lại retrieval coverage và kiểm tra bằng search mở rộng khi đánh giá offline.

### Deadline hết giữa batch

Engine Python kiểm deadline trước từng chunk nội bộ. Group chưa chạy có thể trả `failure_reason=deadline_exceeded`; client phải xử lý theo từng result, không giả định HTTP 200 nghĩa mọi group đều có logits.

### Caller timeout khi model vẫn chạy

Forward CPU không bị hủy giữa chừng. Service giữ single-owner cho tới khi forward kết thúc để tránh inference chồng. Vì vậy timeout quá thấp có thể làm caller thất bại nhưng vẫn tiêu thụ capacity trong thời gian ngắn.

### Model/checkpoint không đồng nhất

Startup kiểm architecture, danh sách file, kích thước, SHA-256, tokenizer marker và metadata. Readiness chỉ lên sau load + warmup. Engine nên ghi/kiểm `model_id` và `checkpoint_sha256` để benchmark và production không vô tình dùng hai bundle khác nhau.

## Mã lỗi API

| HTTP | Ý nghĩa | Client xử lý |
|---:|---|---|
| 200 | Request được xử lý; vẫn kiểm từng `failure_reason` | Validate identity và apply policy |
| 400 | Deadline header không hợp lệ | Sửa client, không retry nguyên trạng |
| 411 | Thiếu `Content-Length` | Sửa HTTP client/proxy |
| 413 | Body lớn hơn 1 MiB | Giảm batch/text, không retry nguyên trạng |
| 422 | Sai schema, duplicate ID/query hoặc field | Sửa request builder |
| 429 | Queue đầy | Retry ngắn có jitter nếu còn deadline, hoặc fallback |
| 503 | Chưa ready/inference unavailable | Circuit breaker và fallback |
| 504 | Hết deadline gồm cả queue | Không retry vô hạn; điều chỉnh capacity/budget |

## Startup và health

Lifecycle log mong đợi:

```text
model_loading → model_loaded → model_ready
joint_request → joint
```

- `/health/live` chỉ chứng minh process sống.
- `/health/ready` chứng minh bundle đã verify, load và warmup.
- Chỉ `joint_request` + `joint` mới chứng minh có traffic inference thật.

Log inference chỉ chứa số group, selected/none, queue và inference milliseconds; không ghi tên hàng hoặc candidate ID.

## Capacity và SLO

Các biến chính:

```text
MODEL_THREADS=6
MODEL_BATCH_SIZE=2
MODEL_QUEUE_SIZE=8
MODEL_MAX_REQUEST_SECONDS=10
```

Không tăng đồng loạt threads, batch và queue mà chưa đo:

- Queue lớn tăng throughput hấp thụ burst nhưng tăng tail latency.
- Batch lớn có thể tăng hiệu suất CPU nhưng chờ gom/forward lâu hơn.
- Threads vượt CPU quota gây contention.
- Timeout client thấp hơn queue + inference p95 tạo request thất bại giả.

Dashboard nên có request rate, queue depth, 429/503/504, queue p50/p95/p99, inference p50/p95/p99, batch groups, SELECT/NONE ratio, model ID và fallback rate phía Java.

Alert khi NONE ratio hoặc fallback ratio đổi đột ngột theo tenant/domain; đó có thể là catalog drift, retrieval regression, CDC lag hoặc model/config sai, không chỉ lỗi model.

## Rollout

1. Verify bundle và chạy unit/smoke local.
2. Chạy benchmark khóa model ID/checksum trên dev và held-out test.
3. Deploy Python, chờ readiness và kiểm warmup latency.
4. Bật Java client ở shadow mode nếu có thể: ghi quyết định nhưng chưa auto-fill.
5. So sánh baseline/mmBERT theo taxonomy case khó và tenant.
6. Bật exact-only routing trước; giữ case không exact qua model nếu capacity cho phép.
7. Chỉ bật entropy fast path hoặc acceptance threshold sau calibration dữ liệu đích.
8. Rollout theo allowlist/tỷ lệ, theo dõi false positive và review feedback.

Rollback nhanh nhất là tắt joint matcher/adaptive routing ở Java hoặc chuyển về baseline/review policy. Không cần xóa checkpoint hoặc thay đổi index để rollback phần inference.

## Kiểm thử bắt buộc

### Python

- Đúng năm candidate và thứ tự candidate được giữ nguyên.
- Duplicate ID, duplicate query ID, field lạ và batch quá giới hạn bị từ chối.
- Candidate cuối vẫn tồn tại sau truncation.
- Output đúng shape `(batch, 6)` và mọi logit hữu hạn.
- Argmax candidate/`NONE` map đúng `selected_index`.
- Queue full, timeout, caller cancellation và inference exception.
- Bundle sai checksum/marker/architecture không lên ready.

### Java integration

- Chỉ group khó được gửi; exact hợp lệ giữ baseline.
- Thiếu năm candidate không thêm dummy.
- Response query/candidate identity sai bị từ chối.
- SELECT qua hard-conflict và acceptance policy.
- NONE không fallback thành auto-match.
- 429/503/504, timeout, circuit breaker và fallback reason.
- Batch trộn exact/easy/hard giữ đúng mapping kết quả.

### End-to-end

- Đáp án đúng ở mỗi vị trí 1–5.
- Không có đáp án trong Top-5.
- Đáp án đúng ngoài Top-5.
- Hard negative khác model/màu/kích thước/số lượng/đơn vị.
- Duplicate name/unit.
- Query typo, viết tắt, rất ngắn và rất dài.
- Index stale/CDC lag để chứng minh lỗi retrieval không bị gán nhầm cho model.

## Checklist điều tra một kết quả sai

1. Query đã đi đúng mode `ADAPTIVE` chưa?
2. Top-5 có đáp án đúng không?
3. Candidate có đúng tenant, active và đúng unit row không?
4. Gate giữ baseline hay thực sự gọi Python?
5. Request có đúng năm ID và đúng thứ tự không?
6. Response dùng model ID/checksum nào?
7. Winner, xác suất, margin và lớp NONE là gì?
8. Java có đổi kết quả do hard conflict/acceptance policy không?
9. Có timeout/circuit/fallback không?
10. Đây là retrieval miss, model error hay policy error?

Phân loại đúng tầng lỗi quan trọng hơn việc nhìn duy nhất Top-1 cuối cùng. Nó quyết định nên sửa index/retrieval, dữ liệu training, threshold hay hạ tầng serving.

