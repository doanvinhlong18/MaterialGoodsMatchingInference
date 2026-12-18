# Vận hành và phục hồi CDC

## Rollout an toàn

Thực hiện theo từng source, không bật đồng loạt khi chưa có baseline và quan sát.

1. Xác nhận migration `MaterialAlias` và schema nghiệp vụ cần thiết đã có.
2. Bật database/table CDC, kiểm tra SQL Server Agent, primary key và quyền dedicated reader.
3. Tạo đầy đủ raw, transaction, heartbeat, dirty, retry và DLQ topics; tắt auto topic creation.
4. Đăng ký connector và chờ connector + task đều `RUNNING`.
5. Chạy probe create/update/delete trên tenant synthetic; kiểm tra `before/after`, LSN và transaction metadata.
6. Bật normalizer, kiểm tra dirty event đúng source/company/reason và consumer lag về 0.
7. Chạy full reindex để tạo baseline vì connector dùng `no_data`.
8. Bật indexer, kiểm tra document create/update/delete và search visibility.
9. Chỉ sau đó mới bật traffic matching hoặc catalog-delta freshness guard cho source đó.

## Health cần quan sát

Không dùng một health check duy nhất cho cả pipeline. Dashboard nên tách:

| Tầng | Tín hiệu chính |
|---|---|
| SQL Server | Agent status, CDC capture/cleanup job, log growth, change-table age |
| Kafka Connect | Connector/task state, restart count, source lag/heartbeat |
| Kafka | Partition under-replicated, disk, end offset, consumer lag, oldest record age |
| Normalizer | workers, paused partitions, last success, input/mapped/noop, retry, DLQ, publish failure |
| Fan-out | `unit_fanout` histogram và spike theo source |
| Indexer | dirty lag, success/delete, retry/DLQ, paused partitions, SQL/embedding/ES latency |
| Elasticsearch | bulk error, version conflict, refresh/search visibility, index health |
| End-to-end | SQL commit → raw event → dirty event → searchable document latency |

Các metric đã có đáng chú ý:

```text
material_matching.cdc.normalizer.workers
material_matching.cdc.normalizer.paused_partitions
material_matching.cdc.normalizer.last_success_timestamp
material_matching.cdc.normalizer.records{source,table,outcome}
material_matching.cdc.normalizer.processing{source,table}
material_matching.cdc.normalizer.unit_fanout{source}
material_matching.cdc.normalizer.retries{tier}
material_matching.cdc.normalizer.dlq{category}
material_matching.cdc.normalizer.kafka_publish_failures
```

Ngưỡng alert phải dựa trên recovery SLA và retention thực tế. Ví dụ, nếu raw retention là 7 ngày thì cảnh báo critical phải đến đủ sớm để còn thời gian sửa và catch up, không chờ lag gần 7 ngày.

## Điều tra một vật tư không đồng bộ

Đi từ nguồn tới đích, giữ cùng `sourceId`, company và material ID:

1. Đọc trạng thái hiện tại trong SQL, xác nhận transaction đã commit.
2. Tìm raw event đúng table/topic và kiểm tra `op`, `before`, `after`, LSN.
3. Tìm dirty event theo aggregate key hoặc deterministic `eventId`.
4. Kiểm tra normalizer retry/DLQ và partition có bị pause không.
5. Kiểm tra indexer consumer lag, retry/DLQ và log reload aggregate.
6. Đọc document qua read alias, kiểm tra source/company/model revision/source position.
7. Chạy query retrieval trước khi kết luận lỗi thuộc reranker hoặc Python inference.

Không log toàn bộ raw payload trong log ứng dụng. Khi cần điều tra dữ liệu tenant, dùng công cụ có kiểm soát truy cập và xóa artifact sau khi xử lý.

## Retry và DLQ

Retry dành cho lỗi có khả năng tự hồi phục; DLQ dành cho record không thể xử lý bằng cùng code/config.

- Retry tiers: 1 phút, 10 phút, 1 giờ; tầng 1 giờ có thể quay vòng cho tới khi hạ tầng phục hồi.
- DLQ giữ lâu (`retention.ms=-1` trong local) để operator không mất bằng chứng.
- Replay mặc định phải dry-run, lọc được source/topic/partition/offset và giới hạn số record.
- Trước `execute`, ghi lại nguyên nhân, bản sửa, phạm vi record và kế hoạch rollback.
- Replay publish về retry đầu vào; không sửa offset nguồn bằng tay nếu chưa hiểu crash window.

## Khi nào phải full reindex

Full reindex là bắt buộc hoặc lựa chọn an toàn khi:

- Khởi tạo connector `snapshot.mode=no_data`.
- Đổi SQL Server node/restore database làm LSN discontinuity.
- Consumer lag vượt retention hoặc topic/offset bị mất.
- Có `TRUNCATE`, bulk load hoặc writer bypass capture.
- Thay mapping, semantic text, tokenizer, embedding model/revision.
- Phát hiện bug mapper/indexer có phạm vi không xác định.
- Không thể chứng minh index hiện tại tương ứng với source hiện tại.

Nên reindex sang generation mới, kiểm tra count/sample/quality, rồi atomic switch alias. Không ghi đè mù index đang phục vụ nếu cần rollback nhanh.

## Xử lý sự cố theo triệu chứng

| Triệu chứng | Kiểm tra đầu tiên | Hành động thường dùng |
|---|---|---|
| Connector `FAILED` sau đổi DB node | LSN và schema-history topic | Tạo connector/schema-history version mới, rồi full reindex |
| Raw có event, dirty không có | Normalizer lag/pause/DLQ | Sửa lỗi, resume hoặc replay có lọc |
| Dirty có, ES không đổi | Indexer lag/retry/DLQ, SQL reload | Khôi phục dependency, replay; reindex nếu phạm vi không rõ |
| Lag tăng sau sửa Unit | Fan-out size và publish/index throughput | Giảm concurrency writer, scale consumer hoặc chạy scoped reindex |
| DLQ poison tăng | Schema/payload/UUID/alias normalization | Sửa mapper/contract trước khi replay |
| Unknown paused partition | Stack trace và record metadata | Fix code/config; không skip offset tùy tiện |
| Search thấy dữ liệu cũ ngay sau save | CDC E2E latency, catalog delta | Bật/kiểm tra freshness guard; không quy lỗi cho inference |
| Duplicate dirty event | Crash/rebalance/commit failure | Xác nhận idempotency/version guard; thường không cần xóa event |

## Kiểm thử bắt buộc khi thay đổi CDC

- Parser cho `c/u/d/r`, null/tombstone và envelope sai.
- Mapping company cũ/mới, ConvertUnit đổi parent, Unit fan-out nhiều trang, alias đổi identity.
- Publish thành công nhưng crash trước commit.
- Publish failure, commit failure và consumer rebalance.
- Poison → DLQ; transient → retry; unknown → pause không commit.
- Dirty duplicate/out-of-order không làm document lùi.
- Delete khi row đã mất; create-delete nhanh; inactive/move scope.
- Probe thật qua SQL Server → Debezium → Kafka → normalizer.
- Smoke indexer với Elasticsearch/embedding thật trên index tạm.
- Full reindex và alias switch có thể chạy lại idempotent.

## Cấu hình hiện tại cần nhớ

- Normalizer mặc định tắt trong base config, profile `dev` bật.
- Consumer group raw: `material-change-normalizer-v1`.
- Consumer group retry: `material-change-normalizer-retry-v1`.
- Dirty topics: `material-goods-dirty-v1`, `material-alias-dirty-v1`.
- Normalizer retry: `material-change-normalizer-retry-{1m,10m,1h}-v1`.
- Normalizer DLQ: `material-change-normalizer-dlq-v1`.
- Base concurrency hiện tại: 6 raw workers, 3 retry workers, fan-out page size 500.

Các giá trị này là implementation hiện tại, không phải API bất biến. Khi đổi tên topic/group phải có kế hoạch migrate offset, retention và rollback.

