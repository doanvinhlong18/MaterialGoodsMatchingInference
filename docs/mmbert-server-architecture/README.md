# Báo cáo hạ tầng và kiến trúc server mmBERT

Cập nhật: **02/12/2026**  
Phạm vi: repository `MaterialGoodsMatchingInference`  
Model: `mmbert-joint-full-epoch3`

## 1. Tóm tắt điều hành

`MaterialGoodsMatchingInference` là một inference service độc lập, chạy model mmBERT fine-tuned trên CPU và cung cấp HTTP API cho Material Goods Matching Engine. Service không truy cập SQL Server, Kafka, Elasticsearch hoặc dữ liệu tenant trực tiếp. Engine Java chịu trách nhiệm retrieval, tenant filtering, chọn đúng năm candidate và áp policy kết quả; server Python chỉ chạy joint inference trên `[candidate_1..candidate_5, NONE]`.

Hiện trạng trong repository là một deployment đơn giản:

- Một process Uvicorn.
- Một model instance được load vào RAM.
- Một hàng đợi hữu hạn và một consumer sở hữu model.
- PyTorch CPU, mặc định 6 threads.
- Docker giới hạn 6 CPU và 4 GiB RAM.
- Model không nằm trong image; được mount read-only khi container chạy.
- Port host chỉ bind `127.0.0.1:8095` trong Docker Compose local.

Thiết kế này phù hợp local/dev hoặc triển khai đồng vị trí với Engine trên một host tin cậy. Để dùng production qua network cần bổ sung ingress/service mesh, TLS, authentication, metrics collection, nhiều replica, rollout/rollback model và load test theo traffic thật.

## 2. Mục tiêu kiến trúc

- Tách vòng đời model khỏi ứng dụng nghiệp vụ Java.
- Khóa chặt model/tokenizer/checkpoint bằng manifest và SHA-256.
- Không cho nhiều inference CPU chạy chồng trong cùng replica.
- Giới hạn queue, request size và deadline để bảo vệ tài nguyên.
- Cho phép Engine fallback an toàn khi model quá tải hoặc không sẵn sàng.
- Không đưa tên hàng, candidate ID hoặc payload nghiệp vụ vào log mặc định.
- Có thể scale ngang bằng nhiều replica độc lập khi cần thêm throughput.

## 3. Kiến trúc logic

```mermaid
flowchart LR
    CLIENT[Matching Engine Java] -->|HTTP joint-match.v1| API[FastAPI / Uvicorn]
    API --> VALIDATE[Schema + body + deadline validation]
    VALIDATE --> Q[Bounded asyncio queue]
    Q --> WORKER[Single queue consumer]
    WORKER -->|to_thread| ENGINE[Inference Engine]
    ENGINE --> TOKEN[Tokenizer + joint input builder]
    TOKEN --> MODEL[mmBERT CPU model]
    MODEL --> RESULT[6 logits + softmax]
    RESULT --> API
    API --> CLIENT

    MANIFEST[Model manifest + checksums] --> LOAD[Verify / load / warmup]
    VOLUME[Read-only model volume] --> LOAD
    LOAD --> MODEL
```

### Ranh giới trách nhiệm

| Thành phần | Trách nhiệm |
|---|---|
| Matching Engine | Retrieval, tenant isolation, Top-5, timeout client, circuit breaker, acceptance/fallback |
| FastAPI | HTTP contract, request limits, readiness, queue admission và error mapping |
| Queue consumer | Tuần tự hóa quyền sử dụng model trong một replica |
| Inference Engine | Tokenize, batching nội bộ, forward, validate output và softmax |
| Model bundle | Encoder, head, tokenizer, metadata và checksum |
| Container/runtime | CPU, memory, filesystem, network và restart policy |

## 4. Kiến trúc triển khai hiện tại

```mermaid
flowchart TB
    HOST[Máy host]
    ENGINE[Matching Engine]
    PORT[127.0.0.1:8095]
    CONTAINER[joint-matcher container]
    UV[Uvicorn :8095]
    PY[Python 3.11 + PyTorch CPU]
    MODEL[(models/mmbert_joint_full)]

    ENGINE --> PORT
    PORT --> CONTAINER
    CONTAINER --> UV
    UV --> PY
    MODEL -->|read-only bind mount| CONTAINER
    HOST --- ENGINE
    HOST --- MODEL
```

### Container image

Image được build từ `python:3.11-slim`, lấy binary `uv` từ image `ghcr.io/astral-sh/uv:0.9.18` và cài dependency bằng `uv.lock`.

Các dependency runtime chính:

| Thành phần | Phiên bản/ràng buộc |
|---|---|
| Python | `>=3.11,<3.13`; image hiện dùng 3.11 |
| FastAPI | `>=0.115,<1` |
| Uvicorn | `>=0.34,<1` |
| Transformers | `5.3.0` |
| PyTorch | `2.10.0+cpu` |
| uv | `0.9.18` trong Dockerfile |

Image đặt `HF_HUB_OFFLINE=1`, vì vậy runtime không tải model từ Hugging Face. `TOKENIZERS_PARALLELISM=false` tránh tokenizer tự tạo thêm thread ngoài kiểm soát.

Model directory bị loại khỏi Docker build context. Container mount:

```text
./models/mmbert_joint_full:/app/models/mmbert_joint_full:ro
```

Điều này giữ image nhỏ hơn, tránh đóng gói weights vào layer và cho phép thay bundle độc lập. Đổi lại, deployment phải cấp đúng bundle trước khi container start.

### Tài nguyên hiện tại

| Tài nguyên | Giá trị mặc định |
|---|---:|
| CPU limit | 6 CPU |
| Memory limit | 4 GiB |
| PyTorch threads | 6 |
| Model batch size | 2 group |
| Request queue | 8 request |
| Max request time | 10 giây |
| API batch | Tối đa 32 group/request |

Checkpoint có khoảng **307,5 triệu tham số**, file weights float32 khoảng **1,23 GB**. RAM thực tế còn gồm model objects, tokenizer khoảng 34 MB, activation, batch tensors, Python/PyTorch native allocations và page cache. Giới hạn 4 GiB là cấu hình hiện tại, không phải kết luận sizing production; cần đo RSS peak trên workload dài và input gần giới hạn.

## 5. Model lifecycle

Startup chạy tuần tự:

```text
model_loading
  → verify manifest/files/SHA-256
  → load config + tokenizer + weights
  → model_loaded
  → warmup bằng input giả
  → model_ready
  → readiness UP
```

Service kiểm tra:

- Architecture phải là `joint_marker_pooling.v1`.
- Bundle có đúng sáu file được khai báo.
- Kích thước và SHA-256 của từng file khớp manifest.
- Metadata task/tuning/max length khớp.
- Marker tokenizer là `256000`, `256001`, `256002`.
- Weights load strict vào architecture hiện tại.

Nếu một bước lỗi, application không lên ready. Healthcheck Docker có `start_period=120s`, gọi `/health/ready` mỗi 10 giây và cho tối đa 30 lần thử.

Readiness trả cả `model_id` và checksum checkpoint. Script smoke đối chiếu hai giá trị này với manifest local để phát hiện mount nhầm model.

## 6. Luồng xử lý request

```mermaid
sequenceDiagram
    participant J as Java Engine
    participant A as FastAPI
    participant Q as Bounded Queue
    participant W as Model Worker
    participant M as mmBERT

    J->>A: POST /v1/joint-match + deadline
    A->>A: Validate schema/body/readiness
    alt Queue full
        A-->>J: 429
    else Accepted
        A->>Q: Enqueue groups + absolute deadline
        Q->>W: Dequeue one request
        W->>M: Tokenize + forward by internal chunks
        M-->>W: 6 logits per group
        W-->>A: Results + queue/inference timings
        A-->>J: 200 joint-match.v1
    end
```

### Concurrency model

FastAPI có thể tiếp nhận nhiều kết nối, nhưng chỉ một coroutine consumer lấy request từ queue và gọi `Engine.predict`. Forward được chạy qua thread phụ để event loop không bị block. Trong một replica không có hai forward chạy song song.

Ưu điểm:

- Tránh oversubscription CPU và memory spike.
- Latency dễ dự đoán hơn multi-worker Uvicorn cùng load model.
- Mỗi replica chỉ giữ một bản weights.

Đánh đổi:

- Throughput mỗi replica bị giới hạn bởi một chuỗi inference.
- Burst lớn chuyển thành queue wait hoặc 429/504.
- Tăng throughput nên scale ngang replica trước khi bật nhiều Uvicorn workers trong cùng container.

### Deadline

Deadline client tính cả queue wait và inference, bị cap bởi `MODEL_MAX_REQUEST_SECONDS`. Service kiểm deadline trước từng chunk model. Caller timeout không làm dừng một forward PyTorch đã bắt đầu; worker vẫn giữ quyền sở hữu model cho tới khi forward kết thúc rồi mới xử lý request tiếp theo.

## 7. API và failure isolation

| Endpoint | Vai trò |
|---|---|
| `GET /health/live` | Process còn sống |
| `GET /health/ready` | Model đã verify/load/warmup |
| `POST /v1/joint-match` | Joint inference cho 1–32 nhóm |

| HTTP | Nguyên nhân |
|---:|---|
| 200 | Request hoàn tất; client vẫn phải kiểm từng `failure_reason` |
| 400 | Deadline header sai |
| 411 | Thiếu `Content-Length` |
| 413 | Body vượt 1 MiB |
| 422 | Sai schema/duplicate IDs/field lạ |
| 429 | Queue đầy |
| 503 | Model chưa ready hoặc inference unavailable |
| 504 | Hết deadline |

Service không echo validation details chứa product text hoặc ID. Exception inference được cô lập theo job và trả lỗi tổng quát.

## 8. Network và bảo mật

### Hiện trạng

- Uvicorn trong container listen `0.0.0.0:8095`.
- Docker Compose chỉ publish ra `127.0.0.1:<host-port>`.
- Không có TLS hoặc authentication trong service Python.
- Không có truy cập DB/ES/Kafka hoặc outbound model download tại runtime.
- Model volume được mount read-only.

Bind loopback là lớp bảo vệ phù hợp khi Engine chạy cùng host. Không expose trực tiếp port 8095 ra LAN/Internet.

### Yêu cầu nếu triển khai qua network

- Đặt sau internal load balancer/ingress hoặc service mesh.
- Dùng mTLS hoặc TLS + service authentication.
- Network policy chỉ cho Matching Engine gọi inference service.
- Giới hạn request body/deadline tại proxy tương thích với service.
- Không bật public access log chứa URL/header nhạy cảm.
- Quản lý model artifact trong registry/object storage nội bộ có checksum và quyền đọc tối thiểu.
- Chạy container non-root, filesystem root read-only và drop Linux capabilities nếu nền tảng hỗ trợ.

Hai mục cuối là khuyến nghị production; Dockerfile hiện tại chưa khai báo `USER` non-root hoặc root filesystem read-only.

## 9. Observability

Log lifecycle hiện có:

```text
model_loading → model_loaded → model_ready
joint_request → joint
```

Trường log gồm model ID/checksum, load/warmup time, số group, queue depth, selected/none, queue time và inference time. Không log query text hoặc candidate ID.

Khoảng trống hiện tại:

- Chưa expose Prometheus metrics endpoint.
- Chưa có distributed trace/correlation ID contract.
- Uvicorn access log đang tắt.
- Chưa có dashboard/alert được định nghĩa trong repo.

Production nên thu thập:

- Request rate và concurrent connections.
- Queue depth, queue wait p50/p95/p99.
- Inference latency p50/p95/p99 theo batch/group count.
- 4xx/429/503/504 và fallback rate phía Java.
- Process RSS, CPU throttling, OOM/restart count.
- Model load/warmup time và readiness duration.
- `SELECT/NONE` ratio theo phiên bản model, nhưng không gắn tenant/product text vào label có cardinality cao.

## 10. Kiến trúc production khuyến nghị

```mermaid
flowchart LR
    E1[Matching Engine replica]
    E2[Matching Engine replica]
    LB[Internal LB / Service]
    I1[mmBERT replica A]
    I2[mmBERT replica B]
    I3[mmBERT replica C]
    REG[(Immutable model artifact)]
    OBS[Metrics / logs / alerts]

    E1 -->|mTLS| LB
    E2 -->|mTLS| LB
    LB --> I1
    LB --> I2
    LB --> I3
    REG -->|init/mount read-only + checksum| I1
    REG -->|init/mount read-only + checksum| I2
    REG -->|init/mount read-only + checksum| I3
    I1 --> OBS
    I2 --> OBS
    I3 --> OBS
```

Mỗi replica giữ một model và một queue riêng. Load balancer chỉ route tới pod ready. Dùng rolling hoặc canary deployment theo model ID/checksum; không ghi đè weights bên trong replica đang chạy.

### Nguyên tắc scale

- Scale ngang theo queue wait, 429 và CPU saturation.
- Giữ một process/model instance mỗi container trừ khi benchmark chứng minh cấu hình khác tốt hơn.
- Đặt CPU request gần CPU limit để PyTorch có tài nguyên ổn định.
- Không đặt memory limit sát RSS trung bình; giữ headroom cho input dài, native allocator và rollout song song.
- Pod disruption budget và ít nhất hai replica nếu inference availability là yêu cầu bắt buộc.
- Java vẫn cần circuit breaker/fallback vì nhiều replica không loại bỏ hoàn toàn failure.

## 11. Rủi ro kiến trúc

| Rủi ro | Ảnh hưởng | Kiểm soát |
|---|---|---|
| Single replica | Mất inference khi restart/OOM | Nhiều replica + fallback Java |
| Queue quá lớn | Tail latency và timeout tăng | Queue hữu hạn, deadline end-to-end, autoscale |
| CPU oversubscription | Latency dao động mạnh | Một model worker/replica, CPU request/limit phù hợp |
| Model mount sai | Kết quả không truy nguyên | Manifest/SHA-256/readiness identity |
| OOM | Container restart, request lỗi | Đo RSS peak, memory headroom, batch limit |
| Public exposure | Rò rỉ dữ liệu/DoS | Internal network, mTLS/auth, rate/body limit |
| Không có metrics | Khó phát hiện saturation | Prometheus/OpenTelemetry và alert |
| Model drift | Chất lượng giảm theo catalog | Canary, evaluation, model ID trong trace |
| Retrieval miss | Model không thể chọn đúng | Theo dõi Top-5 recall; không quy mọi lỗi cho inference |

## 12. Đánh giá hiện trạng

| Hạng mục | Hiện trạng | Đánh giá |
|---|---|---|
| Dependency reproducibility | `uv.lock`, version pin | Tốt |
| Model integrity | Manifest + SHA-256 + strict load | Tốt |
| Resource protection | CPU/memory/queue/body/deadline limit | Tốt cho single node |
| Data isolation | Không truy cập data store, log tối giản | Tốt |
| Local network exposure | Loopback only | Tốt |
| High availability | Một container | Chưa có |
| Transport security | Không TLS/auth trong app | Cần tầng hạ tầng |
| Runtime hardening | Chưa non-root/read-only rootfs | Cần bổ sung |
| Metrics/tracing | Log JSON, chưa metrics endpoint | Cần bổ sung |
| Autoscaling | Chưa có | Cần thiết kế theo môi trường |
| Disaster recovery | Model nằm ngoài image, có checksum | Cần artifact registry/runbook |

## 13. Kết luận

Kiến trúc hiện tại có ranh giới rõ, reproducible và bảo vệ tốt cho một inference server CPU đơn lẻ. Các lựa chọn quan trọng—model offline, bundle có checksum, queue hữu hạn, single-owner và loopback binding—giảm đáng kể rủi ro vận hành local/dev.

Khoảng cách chính tới production không nằm ở code model mà ở lớp nền tảng: HA, secure service-to-service networking, metrics/alerting, artifact distribution, runtime hardening và capacity test. Khuyến nghị giữ nguyên nguyên tắc “một model worker mỗi replica”, scale ngang và để Matching Engine tiếp tục sở hữu circuit breaker/fallback.

Xem [Runbook triển khai](deployment-runbook.md) để cài đặt, kiểm chứng, sizing và rollback.

