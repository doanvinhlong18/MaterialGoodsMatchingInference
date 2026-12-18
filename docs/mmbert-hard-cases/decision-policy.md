# Policy xử lý các case khó

## Hai tầng quyết định

Tích hợp có hai policy tách biệt:

```text
retrieval/ranking → routing policy → mmBERT → acceptance policy → kết quả nghiệp vụ
```

Trộn hai tầng này dễ tạo lỗi cấu hình. Một threshold dùng để tiết kiệm inference không nên đồng thời được diễn giải là xác suất match đúng.

## Routing trước model

### Fast path được phép

Giữ baseline không gọi model khi:

- Exact nguyên văn duy nhất đã xác minh trên toàn tenant/scope.
- Candidate còn active và không có hard attribute conflict.
- Không có ambiguity do nhiều row trùng tên/đơn vị.

Nếu dùng entropy policy đã calibration trên dữ liệu đích, có thể thêm fast path cho phân bố Top-5 tập trung. Tuy nhiên phải khóa policy theo score source, embedding model/revision và attribute rules. Thay bất kỳ thành phần nào cần calibration lại.

### Chuyển sang mmBERT

Nên gọi model khi đủ năm candidate và có một trong các tín hiệu:

- Không có exact duy nhất.
- Top-1/Top-2 gần nhau hoặc phân bố điểm dàn đều.
- Lexical/semantic không đồng thuận.
- Các candidate cùng họ sản phẩm nhưng khác thuộc tính quan trọng.
- Query có khả năng không khớp candidate nào.
- Retrieval trả nhiều biến thể gần giống khiến điểm độc lập từng cặp khó phân biệt.

### Không nên gọi model

- Shortlist dưới năm candidate.
- Candidate không qua tenant/state validation.
- Query/candidate contract hỏng hoặc thiếu ID ổn định.
- Model service đang bị circuit breaker/open và policy đã chuyển sang fallback.
- Case cần logic nghiệp vụ không có trong input, ví dụ quy đổi đơn vị hoặc ràng buộc chứng từ.

## Acceptance sau model

### Model chọn candidate

Với winner `k`:

```text
p_select = probabilities[k]
margin = probabilities[k] - max(probabilities[j], j != k)
```

Java có thể yêu cầu:

```text
p_select >= minimum-select-probability
margin >= minimum-select-margin
```

Hai giá trị hiện mặc định 0 để giữ nguyên argmax checkpoint. Chỉ nâng threshold sau calibration có nhãn, vì threshold tùy ý có thể tăng precision nhưng làm giảm coverage và đẩy nhiều case đúng sang review.

Candidate vẫn bị từ chối nếu vi phạm invariant nghiệp vụ dù xác suất cao. Model confidence không được override hard conflict.

### Model trả NONE

`NONE` có nghĩa:

> Trong đúng năm candidate được gửi, model đánh giá không candidate nào phù hợp hơn lớp NONE.

Nó không chứng minh toàn catalog không có đáp án. Nguyên nhân có thể là:

- Catalog thực sự không có vật tư tương ứng.
- Retrieval bỏ sót đáp án đúng ngoài Top-5.
- Dữ liệu index cũ/thiếu do CDC hoặc reindex.
- Query thiếu context/đơn vị.
- Model dự đoán sai.

Vì vậy kết quả nghiệp vụ nên là `UNMATCHED` hoặc `REVIEW`, không tự fallback sang baseline Top-1. Ép chọn Top-1 sau `NONE` làm mất mục đích chính của lớp NONE và có thể auto-fill vật tư sai.

## Taxonomy các case khó

| Nhóm | Ví dụ | Điều model có thể giúp | Giới hạn |
|---|---|---|---|
| Biến thể thuộc tính | PVC phi 27 vs phi 8.5 | So sánh đồng thời tên và khác biệt quy cách | Thuộc tính bị cắt/không có trong text thì model không thấy |
| Nhiều sản phẩm gần tên | Bút xanh 0.5/0.7, ruột bút/bút | Chọn candidate đúng ngữ cảnh | Cần candidate đúng trong Top-5 |
| Query nhiễu | Viết tắt, sai chính tả nhẹ | Fine-tuning có thể chịu biến thể ngôn ngữ | Nhiễu ngoài miền training vẫn rủi ro |
| Không có đáp án | Thẻ treo chìa khóa nhưng shortlist toàn khóa cáp | Lớp `NONE` ngăn ép match | Không kết luận được toàn catalog không có đáp án |
| Trùng tên | Nhiều row cùng name/unit | Có thể dùng context khác trong name | Nếu input giống hệt nhau thì model không thể phân biệt ID |
| Đơn vị | Mét/Cái/Hộp | Dùng unit text như một feature | Không thực hiện conversion nghiệp vụ |
| Tenant/catalog drift | Mẫu mới khác training | Có thể vẫn generalize một phần | Cần benchmark và calibration lại |

## Chính sách fallback khi model lỗi

Fallback phải ưu tiên không tạo false positive:

| Tình huống | Hành vi khuyến nghị |
|---|---|
| Queue đầy/429 | Retry có giới hạn ở client nếu còn deadline; sau đó suggestion/review |
| Timeout/504 | Không gọi chồng vô hạn; dùng baseline như suggestion không auto-accept |
| Model unavailable/503 | Circuit breaker, ghi fallback reason, giữ đường retrieval hoạt động |
| Response sai identity/schema | Xem như protocol failure, không dùng selected index |
| Thiếu Top-5 | Không thêm dummy; suggestion/review |
| `NONE` | `UNMATCHED/REVIEW`, không ép fallback thành SELECT |

Nếu nghiệp vụ bắt buộc luôn trả một suggestion, cần phân biệt rõ `suggestedCandidate` với `acceptedMatch`. Fallback có thể điền suggestion cho người dùng xem, nhưng không được gắn cùng confidence semantics với model-accepted match.

## Dữ liệu dùng calibration

Dataset đánh giá phải có:

- Case đáp án đúng nằm ở vị trí 1–5.
- Case đúng nằm ngoài Top-5 để đo retrieval miss.
- Case `NONE` thực sự.
- Query theo từng tenant/domain, bao gồm typo và mô tả ngắn.
- Hard negatives cùng họ sản phẩm nhưng sai quy cách.
- Duplicate/trùng tên và thay đổi đơn vị.

Chia dev/test theo query hoặc entity group để tránh leakage. Fit routing/acceptance threshold trên dev; khóa policy trước khi chạy held-out test. Báo riêng:

- Top-5 recall.
- SELECT accuracy khi đáp án có trong Top-5.
- NONE precision/recall.
- Auto-accept precision và coverage.
- End-to-end accuracy tính cả retrieval miss.
- Tỷ lệ model call, fallback, review và latency.

Không tối ưu chỉ accuracy trên SELECT rồi bỏ qua false positive của case NONE hoặc catalog miss.

