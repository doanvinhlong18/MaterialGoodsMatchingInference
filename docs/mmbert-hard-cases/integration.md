# Thiết kế tích hợp mmBERT

## 1. Tạo shortlist trước khi gọi model

Engine thực hiện toàn bộ retrieval trước Python:

1. Chuẩn hóa query và trích xuất thuộc tính.
2. Truy hồi lexical BM25 và vector theo đúng source/company.
3. Hợp nhất thứ hạng, áp hard/soft attribute conflict và sắp xếp lại.
4. Xác định exact match duy nhất hoặc case cần đi qua confidence gate.
5. Lấy đúng năm candidate khác ID theo thứ tự hiện tại.

Model nhận thứ tự candidate như một phần contract. `selected_index=0` luôn trỏ tới candidate đầu tiên trong request, không phải một ID model tự tạo. Java phải giữ mapping index → UUID cho tới khi xử lý response.

Không thêm dummy candidate khi thiếu năm ứng viên. Dummy làm input lệch recipe training và có thể khiến xác suất `NONE` hoặc candidate thật mất ý nghĩa. Case thiếu Top-5 đi theo policy suggestion/review của Java.

## 2. Điều kiện gọi model

Default hiện tại là `exact-only`:

- Exact nguyên văn duy nhất, đúng tenant và không hard conflict: giữ baseline.
- Các case còn lại: gọi mmBERT nếu có đủ năm candidate hợp lệ.

Engine có hỗ trợ gate entropy Top-5 để bỏ qua model khi phân bố baseline đủ tập trung, nhưng policy phải được calibration trên dữ liệu đích. Policy synthetic không được tự bật cho catalog công ty vì một Top-1 nổi bật vẫn có thể là đáp án sai khi cả shortlist không phù hợp.

Các điều kiện bảo vệ trước model:

- Candidate thuộc đúng source/company và còn active.
- Có đúng năm ID khác nhau.
- Candidate đã qua hard-conflict handling theo policy hiện tại.
- Không dùng điểm NaN/vô hạn hoặc shortlist có contract hỏng.
- Không để exact chưa xác minh tính duy nhất đi qua fast path chỉ vì entropy thấp.

## 3. HTTP contract

Endpoint:

```text
POST /v1/joint-match
Content-Type: application/json
Content-Length: bắt buộc
X-Request-Timeout-Ms: tùy chọn
```

Request tối đa 32 nhóm:

```json
{
  "schema_version": "joint-match.v1",
  "groups": [
    {
      "query_id": "q-01",
      "query": {
        "name": "bút bi xanh 0.5mm",
        "unit": null
      },
      "candidates": [
        {"id": "c1", "name": "Bút bi xanh 0.5 mm", "unit": "Cái"},
        {"id": "c2", "name": "Bút bi xanh 0.7 mm", "unit": "Cái"},
        {"id": "c3", "name": "Bút bi đỏ 0.5 mm", "unit": "Cái"},
        {"id": "c4", "name": "Ruột bút bi xanh 0.5 mm", "unit": "Cái"},
        {"id": "c5", "name": "Bút chì 2B", "unit": "Cái"}
      ]
    }
  ]
}
```

Validation quan trọng:

- `schema_version` phải đúng `joint-match.v1`.
- Mỗi batch có 1–32 group và `query_id` không trùng.
- Mỗi group có đúng năm candidate ID khác nhau.
- Name không rỗng; unit có thể null.
- Field lạ bị từ chối.
- Body tối đa 1 MiB và phải có `Content-Length`.

Response thành công:

```json
{
  "schema_version": "joint-match.v1",
  "results": [
    {
      "query_id": "q-01",
      "candidate_ids": ["c1", "c2", "c3", "c4", "c5"],
      "model_id": "...",
      "checkpoint_sha256": "...",
      "logits": [2.1, 0.4, -0.2, 0.1, -1.0, -0.8],
      "probabilities": [0.72, 0.13, 0.07, 0.09, 0.03, 0.04],
      "raw_decision": "SELECT",
      "selected_index": 0,
      "failure_reason": null
    }
  ],
  "timings": {
    "queue_ms": 1.2,
    "inference_ms": 18.6
  }
}
```

Java phải xác minh `query_id`, toàn bộ `candidate_ids`, số logits/probabilities, giá trị hữu hạn, `selected_index` và model identity trước khi tin response. Không map theo vị trí batch nếu identity không khớp.

## 4. Cách model dựng input

Text được chuẩn hóa NFC, `casefold` và gộp whitespace:

```text
Name: <normalized name> | Unit: <normalized unit hoặc [missing]>
```

Joint sequence có marker riêng:

```text
<query> query
<candidate> candidate 1
...
<candidate> candidate 5
<none>
```

Độ dài tối đa được chia ngân sách gần đều cho query, năm candidate và marker. Cách cắt theo từng segment giúp candidate cuối không bị biến mất chỉ vì candidate đầu quá dài. Thứ tự, marker ID, tokenizer và `joint_max_length` phải khớp checkpoint; service từ chối bundle sai manifest/checksum.

Model sinh sáu logits từ hidden state tại năm marker candidate và marker `NONE`. Softmax chạy chung trên:

```text
[candidate_1, candidate_2, candidate_3, candidate_4, candidate_5, NONE]
```

Argmax lớp 0–4 tạo `SELECT`; argmax lớp 5 tạo `NONE`. Threshold `0.5` trong metadata checkpoint không thay đổi argmax.

## 5. Batching, queue và deadline

API nhận tối đa 32 group nhưng model xử lý theo `MODEL_BATCH_SIZE`, mặc định 2. Một consumer duy nhất sở hữu model để tránh hai inference CPU chạy chồng và làm latency mất kiểm soát.

- Queue có giới hạn `MODEL_QUEUE_SIZE`, mặc định 8 request.
- Deadline tính từ khi request vào queue, không chỉ thời gian forward.
- `X-Request-Timeout-Ms` bị cap bởi `MODEL_MAX_REQUEST_SECONDS`.
- Queue đầy trả 429.
- Hết deadline trả 504.
- Model chưa ready hoặc inference lỗi trả 503.
- Request sai contract trả 4xx và không echo text/ID nghiệp vụ trong lỗi.

Nếu HTTP caller timeout trong lúc một forward đã bắt đầu, service không chạy inference kế tiếp chồng lên forward cũ. Kết quả cũ có thể bị bỏ vì caller không còn chờ, nhưng quyền sở hữu model chỉ được giải phóng sau khi forward kết thúc.

## 6. Xử lý response tại Java

Response model chỉ là raw model decision. Java tiếp tục:

1. Xác minh response thuộc đúng request và đúng checkpoint mong đợi.
2. Map `selected_index` về candidate gốc.
3. Kiểm tra hard conflict, duplicate name/unit, tie và invariants nghiệp vụ.
4. Áp `minimum-select-probability` và `minimum-select-margin` nếu được cấu hình.
5. Trả `SELECT`, `NONE/REVIEW` hoặc fallback an toàn.

Ngưỡng sau inference độc lập với gate trước inference:

- Gate trả lời “có cần gọi mmBERT không?”.
- Acceptance policy trả lời “có đủ tin để dùng lựa chọn của mmBERT không?”.

Không dùng entropy baseline làm xác suất model đúng và không dùng xác suất mmBERT để chứng minh retrieval đã có coverage.

