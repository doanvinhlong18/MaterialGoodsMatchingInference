# Luồng CDC đồng bộ danh mục vật tư

Cập nhật: **01/12/2026**.

Tài liệu này mô tả luồng Change Data Capture (CDC) đưa thay đổi danh mục từ SQL Server sang Elasticsearch phục vụ Material Goods Matching. Implementation chính nằm trong `MaterialGoodsMatchingEngine` và ứng dụng nghiệp vụ; project Python inference này chỉ nhận shortlist qua HTTP, không đọc Kafka, SQL Server hoặc Elasticsearch.

## Mục tiêu

- Đồng bộ thay đổi của vật tư, đơn vị quy đổi, đơn vị tính và alias mà không quét lại toàn bộ catalog.
- Giữ đủ metadata nguồn để điều tra, replay và chống ghi đè dữ liệu mới bằng event cũ.
- Chấp nhận delivery **at-least-once** và làm consumer idempotent thay vì kỳ vọng exactly-once xuyên SQL Server, Kafka và Elasticsearch.
- Không làm mất event khi publish lỗi: chỉ commit offset nguồn sau khi dirty event, retry event hoặc poison DLQ đã được Kafka xác nhận.
- Có đường full reindex để tạo baseline và phục hồi khi CDC không thể chứng minh tính liên tục.

## Sơ đồ tổng thể

```mermaid
flowchart LR
    APP[BE / import / SQL writer] --> DB[(SQL Server)]
    DB --> LOG[Transaction log + CDC tables]
    LOG --> DBZ[Debezium SQL Server Connector]
    DBZ --> RAW[cdc.source.database.dbo.table]
    RAW --> N[CDC Normalizer]
    N --> MAT[material-goods-dirty-v1]
    N --> ALIAS[material-alias-dirty-v1]
    N --> RETRY[Normalizer retry 1m / 10m / 1h]
    N --> NDLQ[Normalizer DLQ]
    MAT --> IDX[Search Indexer]
    IDX --> SQL[Reload aggregate hiện tại từ SQL]
    SQL --> EMB[Chuẩn hóa + embedding]
    EMB --> ES[(Elasticsearch)]
    IDX --> IRETRY[Indexer retry 1m / 10m / 1h]
    IDX --> IDLQ[Indexer DLQ]
    ES --> SEARCH[Matching Engine retrieval]
    SEARCH --> PY[Python inference khi policy yêu cầu]
```

Luồng không chuyển nguyên trạng row CDC thành document tìm kiếm. Raw event chỉ là tín hiệu “aggregate nào đã bẩn”; indexer tải lại trạng thái hiện tại từ SQL để dựng document hoàn chỉnh. Nhờ vậy một chuỗi update nhanh có thể coalesce, schema document không bị khóa chặt vào schema từng bảng nguồn và event của bảng con vẫn cập nhật đúng vật tư cha.

## Thành phần và ranh giới trách nhiệm

| Thành phần | Trách nhiệm |
|---|---|
| Ứng dụng nghiệp vụ | Ghi dữ liệu hợp lệ trong transaction; có thể ghi transactional outbox bảo vệ khoảng trễ CDC |
| SQL Server CDC | Ghi nhận thay đổi đã commit của bốn bảng nguồn |
| Debezium + Kafka Connect | Đọc log, phát raw envelope kèm LSN/transaction metadata |
| CDC Normalizer | Parse raw envelope, xác định aggregate bị ảnh hưởng, fan-out và phát dirty event ổn định |
| Search Indexer | Reload aggregate từ SQL, tạo/xóa document, embedding và ghi Elasticsearch |
| Full reindex | Tạo baseline hoặc phục hồi khi có khoảng trống CDC |
| Catalog delta/outbox | Che khoảng trễ giữa SQL commit và ES searchable; không thay thế CDC dài hạn |
| Python inference | Chọn trong shortlist đã được Engine gửi; không tham gia đồng bộ catalog |

## Phạm vi dữ liệu

| Bảng nguồn | Ảnh hưởng chuẩn hóa |
|---|---|
| `MaterialGoods` | Một vật tư; đổi `CompanyID` phát removal cho scope cũ và changed cho scope mới |
| `MaterialGoodsConvertUnit` | Vật tư cha ở cả `before` và `after`; hỗ trợ đổi parent |
| `Unit` | Fan-out đến mọi vật tư dùng đơn vị chính hoặc đơn vị quy đổi |
| `MaterialAlias` | Alias global hoặc theo company; đi topic riêng, không dirty toàn catalog |

## Bảo đảm thực tế

| Thuộc tính | Mức bảo đảm |
|---|---|
| Thứ tự | Chỉ có thứ tự trong một Kafka partition; không có tổng thứ tự giữa bảng/source |
| Delivery | At-least-once; duplicate là bình thường sau crash hoặc commit offset lỗi |
| Atomic xuyên hệ thống | Không có transaction chung giữa SQL Server, Kafka và Elasticsearch |
| Delete | Debezium phát envelope `d`; cấu hình hiện tại không phát tombstone Kafka sau delete |
| Snapshot ban đầu | `snapshot.mode=no_data`, vì vậy dữ liệu có sẵn phải được full reindex |
| Tính mới khi query | CDC là eventual consistency; catalog delta/outbox có thể bảo vệ cửa sổ trễ nếu được triển khai |

## Tài liệu chi tiết

- [Pipeline và contract](pipeline.md): topic, event, mapping và quy tắc commit.
- [Edge case và tính nhất quán](edge-cases.md): duplicate, out-of-order, delete, fan-out, crash window và đổi hạ tầng.
- [Vận hành và phục hồi](operations.md): rollout, quan sát, retry/DLQ, replay và full reindex.

## Nguyên tắc thay đổi thiết kế

1. Thêm bảng hoặc event mới phải xác định aggregate key, partition key và hành vi cho `c/u/d/r` trước khi code.
2. Không commit source offset trước khi output tương ứng được Kafka ACK.
3. Không dùng thời gian ứng dụng làm thứ tự thay đổi; giữ `change_lsn`, `commit_lsn`, raw topic/partition/offset.
4. Consumer phải chịu được duplicate và event cũ; replay không được làm document lùi phiên bản.
5. Bất kỳ thay đổi nào làm mất continuity của log đều cần full reindex, không “nhảy offset” để che lỗi.

