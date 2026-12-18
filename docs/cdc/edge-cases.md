# Edge case và tính nhất quán

## Duplicate và crash window

Duplicate có thể xuất hiện khi output đã publish nhưng source offset chưa commit, consumer rebalance, retry/replay hoặc operator chạy lại DLQ. Consumer downstream phải idempotent theo aggregate và source position. Không gửi email/callback hoặc tạo side effect không idempotent trực tiếp từ dirty event.

## Out-of-order

Kafka chỉ giữ thứ tự trong partition. Event của `MaterialGoods`, `ConvertUnit` và `Unit` nằm ở các raw topic khác nhau nên không có tổng thứ tự giữa chúng. Thiết kế reload-current-state giảm phụ thuộc vào thứ tự: dirty event chỉ kích hoạt đọc trạng thái SQL mới nhất.

Vẫn phải bảo vệ Elasticsearch khỏi event cũ hoàn tất sau event mới. Dùng external version hoặc so sánh source position/offset theo contract của indexer; không dùng `sourceTimestampMs` làm khóa thứ tự vì clock có thể lệch và nhiều event cùng timestamp.

## Create rồi delete rất nhanh

Khi indexer xử lý event create sau lúc row đã bị xóa, reload SQL trả rỗng và kết quả đúng là đảm bảo document không còn tồn tại. Không coi “không tìm thấy row” là transient vô hạn.

## Update đổi company

Một vật tư chuyển company phải tạo hai tác động: xóa ở scope cũ và upsert ở scope mới. Chỉ đọc `after.CompanyID` sẽ để lại document rác và có nguy cơ lộ dữ liệu chéo tenant.

## ConvertUnit đổi parent hoặc parent đã xóa

Update phải dirty cả parent trong `before` và `after`. Nếu parent đã bị xóa trước lúc normalizer lookup company, event có thể thành noop; event MaterialGoods/delete tương ứng hoặc full reindex phải bảo đảm cleanup. Cần alert nếu `missing_parent_noop` tăng bất thường vì đây có thể là dấu hiệu ordering/retention hoặc dữ liệu mồ côi.

## Unit fan-out lớn

Đổi một đơn vị dùng chung có thể tạo hàng nghìn dirty event. Rủi ro gồm query SQL dài, memory tăng, publish burst và index lag.

Biện pháp hiện có là fan-out phân trang, cursor phải tiến lên và loại trùng material ID. Vận hành cần theo dõi phân phối `unit_fanout`, giới hạn concurrency hợp lý và tránh thay đổi hàng loạt Unit trong giờ cao điểm. Nếu fan-out vượt khả năng SLA, ưu tiên một job reindex theo scope thay vì phát không giới hạn.

## Delete và tombstone

Connector tắt Kafka tombstone. Normalizer phải xử lý envelope `op=d` từ `before`; record value null chỉ là noop phòng vệ. Không bật compaction cho raw topic rồi kỳ vọng tombstone hiện tại làm sạch key, vì contract đang dựa vào retention và replay theo offset.

## Poison record

Ví dụ: UUID sai định dạng, thiếu `before/after`, alias normalize thành rỗng hoặc update thay đổi primary key. Poison được đưa vào DLQ và input offset được commit để partition tiếp tục. Chỉ replay sau khi đã sửa code/data contract; replay nguyên record chưa sửa chỉ tạo vòng lặp.

## Unknown exception

Unknown/programming exception không được tự hạ thành poison. Partition bị pause và offset không commit. Điều này làm tăng lag nhưng bảo toàn dữ liệu; alert phải phân biệt “consumer chết” với “partition chủ động pause”.

## Retry ordering

Khi một event transient được chuyển sang topic retry, các raw event sau có thể tiếp tục. Event cũ có thể quay lại sau event mới. Vì indexer reload current state và dùng version guard, đây là hành vi chấp nhận được; nếu một consumer áp patch `before → after` trực tiếp thì thiết kế retry này không an toàn.

## Rebalance trong lúc xử lý

Commit có thể thất bại nếu partition đã bị revoke. Record sẽ được replay bởi owner mới. Mọi output phải chịu duplicate; không được “bù” bằng cách commit offset cao hơn record thực sự hoàn tất.

## Connector mới hoặc đổi SQL Server node

Debezium offset giữ LSN của server cũ. Khi chuyển node/restore database, LSN cũ có thể không tồn tại và connector fail. Tạo connector name + schema-history topic phiên bản mới, giữ topic prefix nếu muốn normalizer giữ contract, sau đó full reindex. `snapshot.mode=no_data` không bù thay đổi xảy ra trong thời gian gián đoạn.

## Retention không đủ

Nếu consumer lag vượt retention của raw/dirty/retry topic, dữ liệu đã mất khỏi Kafka và không thể chứng minh continuity. Cách phục hồi là dừng/kiểm soát writer nếu cần, sửa hạ tầng, full reindex từ SQL và đặt lại consumer theo runbook; không reset offset sang latest rồi tuyên bố hệ thống đã đồng bộ.

## Bulk load, TRUNCATE và bypass capture

`TRUNCATE` không tạo DML CDC event như delete từng row. Bulk/import có thể bỏ qua đường capture tùy cách thực thi. Mọi job loại này phải có hợp đồng rõ: hoặc phát dirty/outbox đầy đủ, hoặc bắt buộc full reindex sau khi hoàn tất.

## Schema evolution

- Thêm field tùy chọn: consumer cũ phải bỏ qua được.
- Đổi nghĩa/xóa field: tạo schema version mới và hỗ trợ giai đoạn song song.
- Đổi topic/key: coi là migration có kế hoạch vì ảnh hưởng partitioning, ordering và consumer offsets.
- Thay semantic text hoặc embedding model: CDC vẫn chạy nhưng toàn bộ document cũ không tự đổi; cần full reindex sang generation/index mới.

## Alias global và alias theo company

Alias global có `CompanyID=null`; alias company phải cách ly theo tenant. Update làm đổi scope hoặc normalized alias cần removal key cũ và upsert key mới. Không fan-out alias thành dirty toàn catalog nếu alias chỉ được áp ở query preprocessing.

## Catalog delta/outbox và CDC

Transactional outbox ghi cùng transaction nghiệp vụ có thể giúp request thấy dữ liệu mới trong lúc CDC/ES chưa kịp. Nó không thay thế raw CDC, retry, DLQ hay full reindex:

- Outbox bảo vệ cửa sổ freshness trên đường đọc.
- CDC duy trì index tìm kiếm lâu dài.
- Chỉ xóa pending khi index mới đã visible và token/revision vẫn khớp.
- TTL không phải bằng chứng Elasticsearch đã nhận đúng revision.

## Ma trận xử lý nhanh

| Tình huống | Hành vi mong đợi |
|---|---|
| Raw duplicate | Dirty duplicate được chấp nhận; index không lùi version |
| Dirty duplicate | Reload/upsert idempotent |
| Row không còn tồn tại | Xóa/giữ absent document, không retry vô hạn |
| SQL/network tạm lỗi | Retry có backoff |
| Payload sai contract | DLQ và commit input |
| Bug chưa phân loại | Pause partition, không commit |
| Mất offset/retention | Full reindex |
| Đổi embedding model | Reindex generation mới |
| CDC lag nhưng outbox còn pending | Query loại bản ES cũ và hợp nhất bản SQL hiện tại |

