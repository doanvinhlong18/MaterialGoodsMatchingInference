# Material Goods Matching Inference

Python server độc lập phục vụ mmBERT fine-tuned cho Material Goods Matching Engine. Cả serving code và model nằm trong project này; Engine Java chỉ gọi HTTP.

```text
MaterialGoodsMatchingInference/
  src/joint_matcher/       # API, queue, preprocessing, custom encoder/head
  tests/                  # fabricated fixtures, không nạp checkpoint lớn trong unit tests
  models/mmbert_joint_full/
  scripts/
  pyproject.toml + uv.lock
  Dockerfile + docker-compose.yml
```

## Chạy local

Yêu cầu: `uv`, Python 3.11 (uv có thể cấp interpreter), khoảng 4 GB RAM trống cho CPU service. Model đã được chuyển từ Engine vào `models/mmbert_joint_full`, đủ 6 file theo `model-manifest.json`. Weights và tokenizer lớn được Git ignore.

```powershell
cd D:\Work\MaterialGoodsMatchingInference
uv sync --locked
uv run --locked python -m joint_matcher.manage verify
.\scripts\start.ps1
```

Server bind `127.0.0.1:8095`. Load và warm-up một lần; endpoint ready chỉ thành công sau khi hoàn tất. Đường dẫn model mặc định resolve theo project root, không phụ thuộc thư mục đang đứng khi chạy. `MODEL_DIRECTORY` cho phép override bằng đường dẫn tuyệt đối hoặc tương đối theo root này.

Kiểm tra từ terminal khác:

```powershell
.\scripts\test-infrastructure.ps1
```

Dừng local bằng Ctrl+C ở terminal chạy server hoặc `scripts/stop.ps1 -Local` trên Windows (script kiểm tra đúng process thuộc project trước khi dừng). Chạy Docker: `scripts/start.ps1 -Docker`; dừng Docker: `scripts/stop.ps1`. Container mount thư mục model read-only, model không nằm trong image build context. Cấu hình mẫu ở `.env.example`; copy thành `.env` khi cần override.

## API

- `GET /health/live`
- `GET /health/ready`: model ID và checkpoint checksum.
- `POST /v1/joint-match`: JSON có `Content-Length`; optional `X-Request-Timeout-Ms` tính cả queue wait, bị cap bởi cấu hình server.

```json
{
  "schema_version": "joint-match.v1",
  "groups": [{
    "query_id": "q1",
    "query": {"name": "bút bi xanh 0.5mm", "unit": null},
    "candidates": [
      {"id": "c1", "name": "bút bi xanh 0.5mm", "unit": "cái"},
      {"id": "c2", "name": "bút bi đỏ 0.5mm", "unit": "cái"},
      {"id": "c3", "name": "giấy a4", "unit": "ram"},
      {"id": "c4", "name": "thước kẻ 20cm", "unit": "cái"},
      {"id": "c5", "name": "bút chì 2b", "unit": "cái"}
    ]
  }]
}
```

Response `results` giữ query ID, candidate IDs đúng thứ tự input, 6 logits, 6 probabilities, `raw_decision=SELECT|NONE`, `selected_index=0..4|null`, model ID/checksum và failure reason. `timings` chứa queue/inference milliseconds. Softmax chạy trên `[c1,c2,c3,c4,c5,NONE]`; NONE nói về shortlist được gửi. Threshold 0.5 trong metadata không được dùng để thay đổi argmax joint.

Java chịu trách nhiệm tenant filtering, hybrid retrieval, confidence gate, acceptance/REVIEW policy và map UUID/unit rows. API này không tự truy cập DB, ES hoặc TEI. Dùng đúng 5 distinct candidate IDs, không thêm dummy candidate. Text được normalize NFC + casefold + whitespace, format `Name: ... | Unit: ...`, cắt từng field để giữ tất cả candidates trong budget training.

Phương pháp chọn khi nào gọi model fine-tuned, công thức entropy Top-5, cách calibration ngưỡng và cấu hình Engine được mô tả tại [Entropy confidence gate](docs/entropy-confidence-gate.md). Gate chạy ở Java trước khi gọi Python; confidence độ tập trung của baseline tách biệt với xác suất softmax của mmBERT.

Engine hiện tự nạp profile `adaptive` khi chạy `dev`: exact nguyên văn duy nhất giữ baseline, các trường hợp còn lại gọi mmBERT nếu đủ 5 ứng viên. Policy entropy từ synthetic dev không tự áp vào catalog công ty. Sau thay đổi cấu hình cần khởi động lại Engine; log `Matching mode=ADAPTIVE` xác nhận mode thực tế. Python ghi `model_loading` → `model_loaded` → `model_ready` lúc startup và `joint_request` → `joint` khi có inference; trường `none`/`selected` là số nhóm theo quyết định model.

Một worker model, bounded queue; request timeout không cho phép inference tiếp theo chạy chồng lên inference chưa kết thúc. Queue đầy trả 429, deadline hết trả 504, inference unavailable trả 503. Validation errors không echo product text/IDs. Chỉ bind loopback trên host; triển khai remote cần đặt ingress/auth theo môi trường.

## Kiểm chứng

```powershell
uv run --locked pytest
uv run --locked ruff check .
uv run --locked python -m joint_matcher.manage smoke
```

`smoke` dùng input giả và checkpoint thật; báo load time, logits và vài forward timings. Đây không phải benchmark production. `verify` kiểm tra file sizes, SHA-256 và architecture trước load. Checkout mới có manifest/metadata nhưng cần cấp weights/tokenizer từ đúng bundle:

```powershell
uv run --locked python -m joint_matcher.manage import --source-directory 'D:\model-bundle\mmbert_joint_full'
```

Import không ghi đè file khác checksum. Runtime được khóa bằng `uv.lock`, Python 3.11, Transformers 5.3.0 và PyTorch 2.10.0+cpu.
