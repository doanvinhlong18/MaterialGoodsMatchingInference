# Tích hợp mmBERT cho các case khó

Cập nhật: **02/12/2026**.

Tài liệu này mô tả cách Material Goods Matching Engine dùng model mmBERT fine-tuned để xử lý các truy vấn mà pipeline retrieval/ranking cơ sở không nên tự động chốt. Model chạy trong service Python của repository này; việc truy hồi, chọn case cần gọi model và áp policy kết quả nằm ở Engine Java.

## Mục tiêu tích hợp

- Giữ đường nhanh cho case rõ ràng, đặc biệt exact match duy nhất và không có xung đột thuộc tính.
- Dùng model joint để so sánh đồng thời query với đúng năm ứng viên khó phân biệt.
- Cho phép model trả `NONE`, tránh ép chọn một vật tư khi cả shortlist đều sai.
- Cô lập model serving khỏi DB, Elasticsearch và logic tenant.
- Khi model lỗi hoặc quá tải, hệ thống trả kết quả an toàn theo policy thay vì biến lỗi hạ tầng thành một match chắc chắn.

## “Case khó” là gì?

Một case khó không đơn giản là query có điểm thấp. Nó là case mà pipeline cơ sở chưa có đủ bằng chứng để tự động chọn Top-1, ví dụ:

- Không có exact nguyên văn duy nhất.
- Nhiều ứng viên có tên gần giống, khác model, kích thước, màu, số lượng hoặc đơn vị.
- Điểm Top-5 dàn đều hoặc Top-1 không tách biệt đáng tin cậy.
- Lexical và semantic retrieval đưa ra thứ hạng khác nhau.
- Shortlist nhìn có vẻ liên quan nhưng có khả năng không chứa đáp án đúng.
- Query ngắn, viết tắt, sai chính tả hoặc thiếu thuộc tính phân biệt.
- Có nhiều bản ghi trùng tên/đơn vị nên Top-1 không đủ duy nhất để auto-fill.

Ngược lại, mmBERT không phải công cụ sửa mọi lỗi. Model không thể chọn vật tư không xuất hiện trong năm candidate, không tự đọc thêm catalog, không kiểm tra tenant và không thực hiện quy đổi đơn vị nghiệp vụ.

## Luồng tổng thể

```mermaid
flowchart TD
    Q[Mô tả hóa đơn] --> RET[BM25 + vector retrieval]
    RET --> RRF[Hợp nhất, phạt thuộc tính, sắp xếp]
    RRF --> EXACT{Exact duy nhất và hợp lệ?}
    EXACT -->|Có| BASE[Giữ baseline Top-1]
    EXACT -->|Không| GATE{Có cần mmBERT?}
    GATE -->|Không| BASE
    GATE -->|Có, đủ 5 candidate| CALL[POST /v1/joint-match]
    GATE -->|Thiếu candidate| SAFE[Suggestion hoặc REVIEW]
    CALL --> RAW{Argmax 6 lớp}
    RAW -->|Candidate 1..5| ACCEPT[Java validation + acceptance policy]
    RAW -->|NONE| UNMATCH[UNMATCHED / REVIEW]
    ACCEPT -->|Đạt| SELECT[SELECT]
    ACCEPT -->|Không đạt| UNMATCH
    CALL -->|Timeout / lỗi| FALLBACK[Fallback an toàn]
```

## Ranh giới trách nhiệm

| Thành phần | Trách nhiệm |
|---|---|
| Engine Java | Tenant filtering, retrieval, Top-5, confidence gate, HTTP client, validation và quyết định cuối |
| Python inference | Chuẩn hóa text theo checkpoint, chạy mmBERT, trả logits/probabilities và argmax `SELECT/NONE` |
| Checkpoint | Học quan hệ joint giữa query, năm candidate và lớp `NONE` |
| UI/nghiệp vụ | Hiển thị suggestion/review và xác nhận trước khi lưu nếu policy yêu cầu |

## Tài liệu chi tiết

- [Thiết kế tích hợp](integration.md): pipeline, request/response, batching và timeout.
- [Policy cho case khó](decision-policy.md): routing trước model và acceptance sau model.
- [Edge case, vận hành và kiểm thử](edge-cases-operations.md): giới hạn, fallback, quan sát và rollout.

Tài liệu [Entropy confidence gate](../entropy-confidence-gate.md) giữ chi tiết công thức/calibration lịch sử. Bộ tài liệu này tập trung vào thiết kế tích hợp end-to-end và cách dùng model an toàn.

## Kết luận thiết kế

mmBERT là tầng **ra quyết định trên shortlist**, không phải tầng retrieval. Chất lượng cuối cùng có dạng:

```text
end-to-end quality
  = candidate recall
  × model selection quality
  × acceptance-policy correctness
  × infrastructure availability
```

Nếu candidate recall bằng 0 thì model tốt đến đâu cũng không thể chọn đúng. Vì vậy benchmark mmBERT luôn phải báo cả coverage của Top-5, `SELECT`, `NONE`, fallback và kết quả end-to-end; không chỉ báo accuracy trên những sample đã có đáp án trong shortlist.

