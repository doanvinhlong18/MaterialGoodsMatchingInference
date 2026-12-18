# Runbook triển khai server mmBERT

## 1. Artifact bắt buộc

Source checkout cần có:

```text
pyproject.toml
uv.lock
Dockerfile
src/joint_matcher/
models/mmbert_joint_full/
```

Bundle model phải có đúng:

```text
config.json
matcher.json
matcher.pt
teacher.json
tokenizer.json
tokenizer_config.json
model-manifest.json
```

Weights và tokenizer lớn được Git ignore. Không coi checkout thành công là model đã sẵn sàng.

## 2. Kiểm tra trước triển khai

### Local Python

```powershell
cd D:\Work\MaterialGoodsMatchingInference
uv sync --locked
uv run --locked python -m joint_matcher.manage verify
uv run --locked pytest
uv run --locked ruff check .
```

### Docker

```powershell
docker compose config --quiet
docker version
```

Kiểm tra host còn đủ disk cho image, virtual environment, model bundle và Docker layers. Riêng `matcher.pt` khoảng 1,23 GB.

## 3. Cấu hình

Tạo `.env` từ `.env.example` nếu cần override:

```dotenv
MODEL_DIRECTORY=models/mmbert_joint_full
MODEL_THREADS=6
MODEL_BATCH_SIZE=2
MODEL_QUEUE_SIZE=8
MODEL_MAX_REQUEST_SECONDS=10
JOINT_HOST_PORT=8095
JOINT_CPU_LIMIT=6.0
JOINT_MEMORY_LIMIT=4g
```

### Ý nghĩa

| Biến | Ý nghĩa | Lưu ý |
|---|---|---|
| `MODEL_DIRECTORY` | Bundle model | Container đang override thành `/app/models/mmbert_joint_full` |
| `MODEL_THREADS` | PyTorch intra-op threads | Không nên vượt CPU quota |
| `MODEL_BATCH_SIZE` | Số group mỗi forward chunk | Đo latency/RSS trước khi tăng |
| `MODEL_QUEUE_SIZE` | Số HTTP request chờ | Không phải số group |
| `MODEL_MAX_REQUEST_SECONDS` | Cap deadline end-to-end | Bao gồm queue wait |
| `JOINT_HOST_PORT` | Port host loopback | Mặc định 8095 |
| `JOINT_CPU_LIMIT` | CPU limit Docker | Cần tương thích threads |
| `JOINT_MEMORY_LIMIT` | Memory limit Docker | Cần headroom theo đo thực tế |

Service từ chối startup nếu threads, batch, queue hoặc timeout không dương/hữu hạn.

## 4. Khởi động

### Docker Compose

```powershell
.\scripts\start.ps1 -Docker
```

Lệnh build image, start detached và chờ healthcheck. Model được mount read-only, không copy vào image.

### Local process

```powershell
.\scripts\start.ps1
```

Local bind `127.0.0.1:8095`. Script dùng dependency lock và nạp `.env` nếu có.

## 5. Xác minh sau triển khai

```powershell
.\scripts\test-infrastructure.ps1
.\scripts\test-infrastructure.ps1 -LongInput
```

Script xác minh:

- Readiness thành công.
- `model_id` và checkpoint SHA-256 khớp manifest.
- API trả đúng schema.
- Có sáu logits và sáu probabilities.
- Probability hữu hạn, trong `[0,1]` và tổng gần 1.

Kiểm tra thủ công:

```powershell
Invoke-RestMethod http://127.0.0.1:8095/health/live
Invoke-RestMethod http://127.0.0.1:8095/health/ready
docker compose ps
docker compose logs --tail 100 joint-matcher
```

Startup hợp lệ phải có `model_loading`, `model_loaded`, `model_ready` và container healthy.

## 6. Tiêu chí go-live

- Manifest verification pass.
- Unit test, lint và smoke pass.
- Engine gọi đúng endpoint và timeout.
- Engine có circuit breaker/fallback đã test.
- p95/p99 queue + inference thấp hơn client deadline với headroom.
- RSS peak thấp hơn memory limit với headroom.
- Không có CPU throttling kéo dài.
- Model ID/checksum xuất hiện trong readiness và trace triển khai.
- Nếu qua network: TLS/auth/network policy đã hoạt động.
- Rollback về model/image trước đã diễn tập.

## 7. Capacity test

Không suy production throughput từ smoke test. Test tối thiểu cần bao phủ:

- 1, 2, 8 và 32 group/request.
- Text ngắn và gần max length.
- Concurrency tăng dần đến khi xuất hiện queue wait/429.
- Chạy đủ lâu để quan sát RSS/native allocator, không chỉ vài request.
- Cold startup, warm steady state và container restart.
- CPU quota đúng như production.

Ghi lại:

```text
requests/s
groups/s
queue p50/p95/p99
inference p50/p95/p99
end-to-end p50/p95/p99
429/503/504 rate
CPU usage/throttling
RSS current/peak
SELECT/NONE ratio
```

Chọn số replica theo throughput mục tiêu ở mức utilization an toàn, không theo throughput cực đại trước saturation.

## 8. Scale ngang

Mỗi replica phải:

- Mount cùng immutable bundle/checksum.
- Có readiness riêng.
- Giữ một model process/worker.
- Có CPU/memory request và limit rõ ràng.
- Chỉ nhận traffic sau warmup.

Load balancer không cần sticky session vì request độc lập. Queue nằm trong từng replica, do đó thuật toán cân bằng nên tránh dồn request vào pod đang có queue sâu nếu nền tảng hỗ trợ least-request/outlier detection.

Autoscaling không nên chỉ dựa CPU. Kết hợp request rate, queue wait/queue depth, 429 và inference latency. CPU có thể luôn cao trong forward dù queue chưa tích tụ.

## 9. Rollout model mới

1. Đóng gói model vào directory/version bất biến.
2. Verify manifest/checksum offline.
3. Chạy benchmark và smoke với đúng artifact.
4. Start replica canary, chờ warmup/readiness.
5. Gửi traffic nhỏ hoặc shadow traffic.
6. So sánh quality, latency, NONE ratio và fallback.
7. Tăng traffic từng bước.
8. Chỉ xóa artifact cũ sau thời gian rollback an toàn.

Không thay file weights tại mount của container đang chạy. Process đã load weights vào memory, còn readiness/checksum có thể khiến operator hiểu nhầm phiên bản nếu filesystem bị đổi tại chỗ.

## 10. Rollback

Rollback ứng dụng/model:

1. Chuyển traffic khỏi replica lỗi.
2. Deploy lại image + model bundle đã biết checksum.
3. Chờ `/health/ready` và chạy smoke.
4. Khôi phục traffic.
5. Giữ artifact/log của bản lỗi để điều tra.

Nếu toàn bộ inference unavailable, Matching Engine phải chuyển sang fallback/review policy. Không expose service chưa ready chỉ để tránh lỗi; kết quả sai nguy hiểm hơn unavailable có kiểm soát.

## 11. Dừng service

Docker:

```powershell
.\scripts\stop.ps1
```

Lệnh dùng `docker compose down`, không xóa model directory.

Local:

```powershell
.\scripts\stop.ps1 -Local
```

Script chỉ dừng process nếu command line đúng `joint_matcher.app:app` và thuộc project này; nếu port thuộc ứng dụng khác, script từ chối dừng.

## 12. Xử lý sự cố

| Triệu chứng | Kiểm tra | Hành động |
|---|---|---|
| Container không ready | Logs, manifest, mount, memory | Sửa/cấp lại bundle; không bypass verify |
| Checksum mismatch | Artifact source và mount | Loại artifact hỏng, deploy bundle đúng |
| Startup OOM | Memory limit/RSS, concurrent rollout | Tăng memory có đo đạc hoặc giảm footprint |
| 429 tăng | Queue wait, request rate, replica count | Scale ngang hoặc giảm traffic/model-call rate |
| 504 tăng | Queue + inference p99, client deadline | Scale, tune batch/threads, điều chỉnh deadline có cơ sở |
| 503 inference | Exception log, model output, OOM/restart | Cô lập replica, rollback nếu cần |
| CPU 100% nhưng queue thấp | Forward đang dùng quota | Có thể bình thường; xem latency/throttling |
| CPU thấp nhưng queue cao | Worker stuck/dependency/runtime issue | Thread dump/log, restart có kiểm soát |
| NONE ratio tăng | Model ID, input/retrieval/catalog drift | So sánh canary và Top-5 coverage |
| Engine không gọi Python | Mode/profile/gate/circuit | Kiểm log `joint_http` và config Java |

## 13. Backup và phục hồi

Service không giữ state nghiệp vụ. Các artifact cần bảo toàn:

- Source/image digest.
- `uv.lock`.
- Model bundle bất biến.
- `model-manifest.json` và checksum.
- Deployment config và secret/network policy ở tầng hạ tầng.
- Benchmark/evaluation gắn với model ID.

Disaster recovery là dựng replica mới từ image + model artifact đã xác minh. Không cần backup queue vì request đang chờ có thể được Engine retry/fallback theo deadline.

