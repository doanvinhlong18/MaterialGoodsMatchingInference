# Pipeline và contract CDC

## 1. Capture tại SQL Server

CDC được bật ở database và bốn bảng `MaterialGoods`, `MaterialGoodsConvertUnit`, `Unit`, `MaterialAlias`. Mỗi bảng phải có primary key; SQL Server Agent phải chạy. Dedicated CDC reader cần quyền đọc schema `cdc`, metadata database và các bảng nguồn, nhưng không cần quyền ghi nghiệp vụ.

Chỉ transaction đã commit mới xuất hiện trong change table. Rollback không tạo thay đổi downstream. Debezium đọc transaction log và bổ sung metadata như operation, LSN, thời gian nguồn và transaction ID.

Connector dùng:

- `snapshot.mode=no_data`: không phát dữ liệu lịch sử khi khởi tạo connector.
- Raw Debezium envelope: giữ `before`, `after`, `source`, `op`, transaction metadata.
- `tombstones.on.delete=false`: delete chỉ có envelope `op=d`, không có bản ghi null kế tiếp.
- Topic prefix ổn định theo source, ví dụ `cdc.eb99-gr1`.

Raw topic có dạng:

```text
cdc.<source-id>.<database>.dbo.<table>
```

Ví dụ:

```text
cdc.eb99-gr1.EB99_GR1.dbo.MaterialGoods
cdc.eb99-gr1.EB99_GR1.dbo.MaterialGoodsConvertUnit
cdc.eb99-gr1.EB99_GR1.dbo.Unit
cdc.eb99-gr1.EB99_GR1.dbo.MaterialAlias
```

## 2. Chuẩn hóa raw event

Consumer group `material-change-normalizer-v1` đọc raw topics với auto commit tắt, `max.poll.records=1` và isolation `read_committed`. Normalizer chuyển envelope phụ thuộc schema bảng thành dirty event theo aggregate.

### Quy tắc mapping

| Input | Output reason | Ghi chú |
|---|---|---|
| MaterialGoods create/read/update | `MATERIAL_GOODS_CHANGED` | Update đổi company phát thêm removal ở company cũ |
| MaterialGoods delete | `MATERIAL_GOODS_DELETED` | Lấy ID/company từ `before` |
| MaterialGoods đổi company | `MATERIAL_GOODS_SCOPE_REMOVED` + `MATERIAL_GOODS_CHANGED` | Hai dirty event có key theo scope tương ứng |
| ConvertUnit create/update/delete | `CONVERT_UNIT_CHANGED` | Tra company của parent; xét parent trong cả `before` và `after` |
| Unit create/update/delete/read | `UNIT_CHANGED` | Fan-out phân trang đến vật tư đang dùng unit |
| Alias create/read | `ALIAS_UPSERTED` | Scope global nếu `CompanyID=null` |
| Alias update cùng identity | `ALIAS_CHANGED` | Identity gồm source, scope và alias đã normalize |
| Alias đổi identity | `ALIAS_REMOVED` + `ALIAS_UPSERTED` | Xóa key cũ, tạo key mới |
| Alias delete | `ALIAS_REMOVED` | Lấy identity từ `before` |

Nếu ConvertUnit trỏ đến parent không còn tồn tại, mapper ghi nhận noop thay vì tự dựng company không chắc chắn. Unit fan-out dùng cursor theo material ID, loại trùng và kiểm tra cursor phải tiến lên.

### Dirty event v1

Các trường ổn định:

```json
{
  "schemaVersion": 1,
  "eventId": "<raw-topic>:<partition>:<offset>:<aggregate-key>:<reason>",
  "eventType": "MATERIAL_GOODS_DIRTY",
  "sourceId": "eb99-gr1",
  "database": "EB99_GR1",
  "sourceTable": "MaterialGoods",
  "operation": "u",
  "reason": "MATERIAL_GOODS_CHANGED",
  "companyId": "...",
  "materialGoodsId": "...",
  "sourcePosition": {
    "changeLsn": "...",
    "commitLsn": "...",
    "transactionId": "...",
    "sourceTimestampMs": 0,
    "rawTopic": "...",
    "rawPartition": 0,
    "rawOffset": 42
  }
}
```

`eventId` là deterministic theo vị trí raw + aggregate + reason. Nó hỗ trợ trace/dedup, nhưng correctness không được phụ thuộc duy nhất vào một cache dedup hữu hạn. Aggregate key của vật tư là `sourceId|companyId|materialGoodsId`; alias dùng `sourceId|GLOBAL|normalizedAlias` hoặc `sourceId|companyId|normalizedAlias`.

## 3. Publish, retry và commit offset

Normalizer chỉ commit raw offset khi một trong ba kết quả đã được Kafka xác nhận:

1. Tất cả dirty event tương ứng được publish thành công.
2. Lỗi transient đã được publish sang retry topic.
3. Lỗi poison đã được publish sang DLQ.

Nếu publish output thành công nhưng process chết trước commit, raw event được đọc lại và dirty event có thể xuất hiện lần nữa. Đây là crash window dự kiến của at-least-once. Nếu publish thất bại, consumer seek về offset hiện tại để replay.

Phân loại lỗi:

| Loại | Hành vi |
|---|---|
| Poison/data contract | Publish DLQ rồi commit input |
| Transient SQL/network | Retry nhanh `1s → 5s → 15s`, sau đó `1m → 10m → 1h`; tầng 1h tiếp tục quay vòng |
| Kafka publish/commit | Không coi record hoàn tất; seek/replay |
| Unknown/programming | Ghi diagnostic copy, pause partition và không commit |

Unknown error cố ý dừng partition để tránh bỏ qua một lỗi code có thể làm sai toàn bộ record phía sau. Operator phải sửa nguyên nhân hoặc quyết định replay có kiểm soát.

## 4. Indexer dựng document hiện tại

Indexer consume `material-goods-dirty-v1`, parse dirty event rồi tải lại aggregate hiện tại từ SQL theo `sourceId`, `companyId`, `materialGoodsId`.

- Nếu aggregate còn active: chuẩn hóa text/attributes, tạo embedding và upsert document.
- Nếu đã xóa, inactive hoặc chuyển scope: xóa/tombstone document tương ứng theo contract store.
- Nhiều dirty event cùng aggregate trong một batch có thể được coalesce về event mới nhất của partition.
- Kafka offset/source position được lưu cùng document và dùng làm version/diagnostic để event cũ không ghi đè event mới.
- Chỉ commit dirty offset sau khi thao tác index hoàn tất hoặc record đã được chuyển sang retry/DLQ.

Indexer có retry/DLQ riêng. Normalizer thành công chỉ chứng minh dirty event đã tồn tại, chưa chứng minh Elasticsearch đã searchable.

## 5. Query và Python inference

Matching Engine truy hồi BM25/vector từ Elasticsearch, hợp nhất/rerank và tạo shortlist. Python inference chỉ được gọi sau bước này theo confidence policy; request chứa query và đúng các candidate đã chọn. Vì vậy:

- CDC lag ảnh hưởng candidate recall trước khi tới Python.
- Python không thể bù một vật tư chưa có trong shortlist.
- Health của inference không phải health của CDC/indexer.
- Khi điều tra kết quả sai cần lần lượt kiểm tra SQL → raw CDC → dirty event → index document → retrieval → rerank/inference.

