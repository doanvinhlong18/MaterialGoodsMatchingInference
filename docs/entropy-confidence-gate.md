# Chuyển sang mmBERT theo độ tập trung của đầu ra

Ngày cập nhật: 28/11/2026. Phương pháp: `top5-score-entropy.v1`, policy schema 2.

## Mục tiêu và vị trí thực thi

Engine dùng độ tập trung của phân bố điểm Top-5 để quyết định có cần gọi model fine-tuned:

- Một ứng viên nổi bật, entropy thấp: giữ Top-1 baseline, tiết kiệm một lần inference mmBERT.
- Nhiều ứng viên gần ngang nhau, entropy cao: gửi đúng 5 ứng viên sang Python để mmBERT chọn một ứng viên hoặc `NONE`.

Gate chạy **trong Engine Java, trước HTTP request tới Python**. Server Python này chỉ chạy mmBERT cho các nhóm Engine gửi tới. Đặt gate sau mmBERT sẽ không tiết kiệm được inference. Không cần đổi API `/v1/joint-match`, checkpoint hoặc image Python cho thay đổi này.

```mermaid
flowchart TD
    Q[Query] --> R[E5 query embedding + BM25/vector retrieval]
    R --> B[RRF + phạt thuộc tính + sắp xếp]
    B --> X{Exact nguyên văn duy nhất và hợp lệ?}
    X -->|Có| BASE[Giữ baseline]
    X -->|Không| G{Top-5 hợp lệ và entropy thấp?}
    G -->|Có| BASE
    G -->|Không, đủ 5 ứng viên| PY[Python: mmBERT fine-tuned]
    G -->|Thiếu 5 ứng viên| SHORT[Gợi ý hợp lệ hoặc review]
    PY --> OUT[SELECT / NONE / REVIEW]
```

## Điểm đầu vào

Lấy đúng 5 ứng viên đầu sau bước trừ phạt thuộc tính và sắp xếp trong `AdaptiveMaterialSearchService`. Điểm này được đánh dấu `scoreSource=attribute-adjusted-rrf-top5.v1`.

RRF hợp nhất thứ hạng của BM25 và vector, không lấy trung bình điểm BM25 và cosine:

```text
RRF(c) = Σ_branch 1 / (rrfK + rank_branch(c))
normalizedRRF(c) = RRF(c) / (2 / (rrfK + 1))
s(c) = max(0, baselineScore(c) - attributePenalty(c))
```

`baselineScore` của ứng viên được đánh dấu exact là 1; ứng viên khác bị chặn trên ở 0.999. Exact chưa xác minh duy nhất không được đi qua nhánh entropy. `attributePenalty` gồm phạt mềm và phạt hard conflict theo cấu hình. Danh sách Top-5 được lấy **sau** khi sắp xếp lại theo `s(c)`. Không dùng điểm sau mmBERT hoặc GTE để tính gate.

RRF là điểm xếp hạng, **không phải xác suất đúng**. Vì vậy `s=0.9` không có nghĩa là độ chính xác 90%.

## Công thức confidence

Với `s₁ ≥ s₂ ≥ … ≥ s₅`, dùng softmax có temperature dương `T`:

```text
wᵢ = exp((sᵢ - s₁) / T)
pᵢ = wᵢ / Σⱼ wⱼ
H = -Σᵢ pᵢ × ln(pᵢ) / ln(5)
C = 1 - H
```

Trừ `s₁` giúp softmax ổn định số học. Quy ước `0 × ln(0) = 0`. Chặn sai số số thực để `H` nằm trong `[0,1]`.

- `H` gần 0, `C` gần 1: điểm tập trung.
- `H` gần 1, `C` gần 0: điểm dàn đều.
- Giữ baseline khi `H <= max_normalized_entropy`, tương đương `C >= 1 - max_normalized_entropy`.
- Gọi mmBERT khi vượt ngưỡng, nếu có đủ 5 ứng viên.

`pᵢ` là phân bố trọng số giữa 5 ứng viên. `C` là **độ tập trung**, chưa phải xác suất Top-1 đúng đã được calibration. Calibration ở đây chọn quy tắc routing theo nhãn dev, không biến RRF thành xác suất đúng tuyệt đối. Phân bố baseline không có lớp `NONE`; tất cả 5 ứng viên vẫn có thể sai dù điểm rất tập trung.

Ví dụ số học dùng để đối chiếu hai triển khai, không phải cấu hình vận hành:

| Điểm Top-5 | T | H |
|---|---:|---:|
| `[0.9, 0.6, 0.4, 0.2, 0.1]` | 0.1 | 0.14774727415660105 |
| `[0.5, 0.5, 0.5, 0.5, 0.5]` | 0.1 | 1 |

## Các điều kiện bảo vệ

Độ tập trung chỉ quyết định fast path khi:

- Có policy entropy schema 2, đúng phương pháp, nguồn điểm và embedding model/revision.
- Có ít nhất 5 ứng viên; chỉ 5 điểm đầu tham gia tính entropy.
- Điểm hữu hạn, nằm trong `[0,1]`, sắp xếp giảm dần; `s₁ > s₂` để tránh đồng điểm Top-1.
- Nhánh semantic hoạt động; Top-1 không hard conflict.
- Không có ứng viên được đánh dấu exact chưa được giải quyết bằng kiểm tra exact riêng.

Exact nguyên văn duy nhất đã xác minh trên toàn tenant và không hard conflict vẫn được giữ baseline trước khi xét entropy. Nhiều exact hoặc exact chưa xác minh duy nhất không được entropy cho qua.

Những kiểm tra này thay cho bộ 5 ngưỡng lexical/semantic cũ. `branchAgreement`, lexical gap, semantic gap, token coverage và lexical similarity còn được ghi để chẩn đoán; chúng không tham gia quyết định entropy. Nếu bỏ trống đường dẫn policy, gate trở về `exact-only.v1`, các case không exact tiếp tục sang mmBERT nếu đủ 5 ứng viên.

## Chọn temperature và ngưỡng trên dev

Code nằm tại project `D:\Work\MaterialGoodsMatchingEngine`:

- `search/ConfidenceGate.java`: tính phân bố, entropy và quyết định routing.
- `benchmark/scripts/calibrate-adaptive-gate.py`: chọn policy từ report dev có nhãn.
- `benchmark/tests/test_adaptive_calibration.py`: kiểm chứng công thức và calibration.
- `benchmark/scripts/evaluate-adaptive.ps1`: chạy E5 → ES → gate → Python thật trên index benchmark riêng.

Script tìm trên lưới `T ∈ {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1}` và `H_max ∈ {0, 0.01, …, 0.99}`. Với từng cặp:

1. Lọc những case đáp ứng điều kiện bảo vệ; tính lại entropy từ `baselineScores`, không tái sử dụng entropy được ghi với temperature khác.
2. Chọn các case `H <= H_max`.
3. Tính `precision = số Top-1 baseline đúng / số case được giữ baseline`.
4. Chỉ nhận cấu hình có ít nhất 30 case và precision quan sát ≥ 99% theo mặc định.
5. Tối đa hóa số case giữ baseline; hòa thì chọn precision cao hơn, rồi temperature lớn hơn, rồi ngưỡng entropy nhỏ hơn.

Tập có nhãn `NONE` được tính là baseline sai nếu gate cho qua. Không dùng held-out test để chọn T/ngưỡng. Exact được xử lý độc lập và không được cộng vào số mẫu để làm đẹp calibration entropy. Không có cặp đủ điều kiện thì script thoát lỗi, không viết policy; file đầu ra cũ, nếu có, vẫn giữ nguyên và không được coi là kết quả lần chạy thất bại.

Các giới hạn trên là precision quan sát, không phải bảo đảm thống kê 99% trên dữ liệu mới. Thay embedding, RRF, boost truy hồi, phạt thuộc tính, catalog hoặc miền dữ liệu cần thu thập dev và calibration lại.

## Chạy lại và bật cấu hình

Khởi động Elasticsearch, E5 và Python theo runbook Engine. Python có thể chạy bằng `docker compose up -d --build --wait` trong project này.

Trong PowerShell tại Engine:

```powershell
cd D:\Work\MaterialGoodsMatchingEngine

# Không truyền GatePolicy: thu thập điểm với exact-only, không dùng test để fit.
.\benchmark\scripts\evaluate-adaptive.ps1 -DatasetSplit dev -IncludeNoneFixtures -Output benchmark/reports/adaptive-local/entropy-dev-20261128.json

python benchmark/scripts/calibrate-adaptive-gate.py --report benchmark/reports/adaptive-local/entropy-dev-20261128.json --output config/adaptive/gate-entropy-synthetic-dev.v2.json --precision 0.99 --minimum-samples 30

# Khóa policy trước khi đo held-out test.
.\benchmark\scripts\evaluate-adaptive.ps1 -DatasetSplit test -GatePolicy config/adaptive/gate-entropy-synthetic-dev.v2.json -CompareAllJoint -IncludeNoneFixtures -Output benchmark/reports/adaptive-local/entropy-test-20261128.json
```

Chạy Engine với `--spring.profiles.active=dev`: profile group `dev` trong `application.yml` tự nạp `adaptive`. `dev,adaptive` tường minh vẫn dùng được. Sau khi sửa cấu hình phải khởi động lại process Java đang chạy; build/test hoặc khởi động Python không đổi mode của process Java cũ. Log startup phải có `Matching mode=ADAPTIVE`, `jointMatcherEnabled=true`, `rerankerEnabled=false`.

**Mặc định gate-policy-file để trống:** giữ exact nguyên văn duy nhất hợp lệ, mọi case khác gọi mmBERT nếu đủ 5 ứng viên. Policy `config/adaptive/gate-entropy-synthetic-dev.v2.json` với **T = 0.05, H_max = 0.74** chỉ là kết quả benchmark synthetic; không tự nạp cho catalog công ty. Kiểm tra thực tế bên dưới cho thấy nó có thể bỏ qua mmBERT dù cả 5 ứng viên đều không phù hợp.

Khi có policy đã kiểm chứng trên dữ liệu đích, cấu hình biến môi trường `MATERIAL_ADAPTIVE_GATE_POLICY_FILE` hoặc property `material-matching.search.adaptive.gate-policy-file`. Đường dẫn resolve theo working directory của Engine; dùng đường dẫn tuyệt đối khi chạy từ IDE ngoài root project. Giá trị rỗng dùng exact-only. Con số `C >= 0.26` tương đương `H <= 0.74` là độ tập trung, không có nghĩa là xác suất đúng 26%.

Policy cũ `gate-synthetic-dev.v1.json` là gate 5 ngưỡng, không tương thích schema 2; Engine từ chối ở startup nếu truyền nhầm. Model ID khác revision hoặc T/ngưỡng không hợp lệ cũng gây lỗi cấu hình ở startup.

## mmBERT sau gate

Python vẫn nhận query + đúng 5 distinct candidate IDs, normalize/serialize theo recipe checkpoint, rồi trả 6 logits và softmax trên `[c1,c2,c3,c4,c5,NONE]`. Chọn argmax để trả `SELECT` hoặc `NONE`. Metadata threshold `0.5` không tham gia routing hoặc thay argmax.

Java kiểm tra kết quả model, xung đột thuộc tính, các ứng viên trùng name/unit, đồng điểm và acceptance policy. `minimum-select-probability` và `minimum-select-margin` là các ngưỡng **sau inference**, độc lập với ngưỡng entropy trước inference. Cả hai đang mặc định 0 để giữ quyết định argmax. `NONE/REVIEW` trả `UNMATCHED`, không ép fallback thành match.

Python timeout/lỗi: Engine giữ gợi ý baseline hợp lệ hoặc review nếu có hard conflict, đồng thời ghi fallback. Thiếu 5 ứng viên không thêm dummy. Output gRPC `confidence` giữ semantics hiện có; `C` của gate chỉ nằm trong trace, không được ghi đè thành xác suất matching gửi về UI.

## Theo dõi và kiểm chứng

Engine ghi `stage=joint_http` với số nhóm, HTTP status và thời gian mỗi lần gọi Python; `stage=joint_fallback` ghi lý do timeout, circuit hoặc lỗi HTTP. Python ghi `model_loading` → `model_loaded` → `model_ready` sau verify/load/warm-up, rồi `joint_request` → `joint` cho mỗi batch nhận được. `joint` chứa số nhóm `selected`/`none`, queue và inference milliseconds. Startup complete chỉ chứng minh model sẵn sàng; phải có `joint_request` và `joint` mới chứng minh đã phục vụ inference. Các log này không chứa tên hàng hay candidate IDs.

`logs/material-adaptive-trace.jsonl` tại Engine chứa `gatePolicyVersion`, `scoreSource`, `baselineScores`, `baselineDistribution`, `temperature`, `normalizedEntropy`, `concentrationConfidence`, `maxNormalizedEntropy`, `entropyCalibrated` và `distributionValid`. Các số entropy chỉ có khi đủ 5 điểm hợp lệ. Không ghi raw description hoặc material IDs vào trace. `concentrated_distribution` là lý do bỏ qua mmBERT; `diffuse_or_ambiguous_distribution` đưa case sang model nếu đủ shortlist.

Kiểm thử Java bao gồm phân bố nhọn/phẳng, đồng điểm, điểm lỗi, thiếu semantic, hard conflict, exact chưa duy nhất, policy sai và batch chỉ gửi phần không chắc sang Python. Python calibration và Java dùng cùng ví dụ số học để đối chiếu công thức. Benchmark dùng catalog mock 875 vật tư, dev 166 SELECT và test 153 SELECT, thêm 8 NONE giả lập mỗi split khi bật `IncludeNoneFixtures`; không dùng DB nghiệp vụ.

## Kết quả local ngày 28/11/2026

Policy `dev-entropy-a001cd310d4f.v2` được fit từ report `entropy-dev-20261128.json`: **T=0.05, H_max=0.74**. Có 121/174 query dev đủ điều kiện entropy fast path, 120 case baseline đúng, precision quan sát **99.17%**. Policy được ghi trước khi chạy test và giữ nguyên sau test.

Held-out test dùng 153 SELECT và 8 NONE giả lập, batch 4, E5/ES và mmBERT Python chạy thật:

| Chỉ số | Kết quả |
|---|---:|
| Bỏ qua mmBERT | 118/161 query (73.29%) |
| Baseline đúng trong các query được bỏ qua | 116/118 (98.31%) |
| SELECT đúng: baseline / entropy ADAPTIVE / gọi mmBERT toàn bộ | 150/153 / 146/153 / 142/153 |
| NONE đúng: entropy ADAPTIVE / gọi mmBERT toàn bộ | 8/8 / 8/8 |
| Tổng đúng của entropy ADAPTIVE, gồm SELECT và NONE | 154/161 |
| Fallback hạ tầng | 0 |
| Tổng thời gian ADAPTIVE / gọi mmBERT toàn bộ, 41 batch | 22.830 / 62.095 ms |
| p95 mỗi batch ADAPTIVE / gọi mmBERT toàn bộ | 1.510 / 3.939 ms |

Tổng thời gian giảm 63.23% so với gọi mmBERT toàn bộ trong lượt đo này. Các thời gian gồm retrieval và inference; là số đo local trong lúc các container khác đang chạy, không phải cam kết latency production.

Fast-path precision test **98.31% thấp hơn target dev 99%**, và SELECT của ADAPTIVE còn thấp hơn baseline 4 case. Đây là bằng chứng về giới hạn tổng quát hóa của entropy trên synthetic data; confidence tập trung không bảo đảm Top-1 đúng và model fine-tuned không luôn sửa được baseline. Giữ nguyên policy dev giúp test còn độc lập; cần nhãn dev mới trên dữ liệu đích trước khi dùng để kết luận chất lượng thực tế.

Replay công thức Python trên report test cho cùng 118 quyết định fast path như Java; sai lệch entropy lớn nhất trên test bằng 0 trong lần đối chiếu. Report dev thu thập bằng exact-only có sai lệch số thực Python/Java tối đa `2.22e-16`. Các report đầy đủ nằm ở `MaterialGoodsMatchingEngine/benchmark/reports/adaptive-local/`, được Git ignore; policy lưu SHA-256 của report dev để truy nguyên.

## Chẩn đoán từ UI trên catalog thực tế cùng ngày

Request lúc 17:47 chạy `mode=HYBRID`, có GTE lỗi `network`, file adaptive trace rỗng: process Java khởi động với `-Dspring.profiles.active=dev` cũ nên chưa gọi gate/mmBERT. Đã sửa profile group để dev tự nạp adaptive; cần Rerun/Restart Engine để áp dụng. Python Docker đã được build lại với log model lifecycle và inference.

Đối chiếu trực tiếp cùng catalog cho thấy ngưỡng synthetic còn có lỗi khác:

| Mô tả hóa đơn | Top-1 baseline trong catalog | H tại T=0.05 | Policy synthetic | mmBERT khi được gọi |
|---|---|---:|---|---|
| Ống lưới dẻo pvc phi 27 | Ống dẫn PVC kết hợp vật liệu dệt ĐK 8,5MM, Hiệu: Bear | 0.67416 | Giữ baseline sai quy cách | NONE ≈ 99.9848% |
| Thẻ treo chìa khóa | Khóa cáp nhẹ phi 6 | 0.08359 | Giữ baseline sai loại hàng | NONE ≈ 99.9872% |

Điểm RRF đo thứ hạng tương đối trong shortlist; một ứng viên có thể vượt xa những ứng viên còn lại dù vẫn không phải đáp án đúng. Chỉ hạ ngưỡng entropy tùy ý không giải quyết được vấn đề có/không có đáp án trong catalog. Vì thế đã bỏ policy synthetic khỏi cấu hình mặc định, giữ chức năng entropy để dùng với calibration trên dữ liệu đích. Công thức và kết quả benchmark lịch sử ở trên giữ nguyên để truy nguyên.

Đã kiểm tra 8 mô tả đọc rõ trong ảnh, cùng tenant có mã `testtồn47`, qua ES/E5 và Python thật. Sáu case không được synthetic gate cho qua đều trả MODEL_NONE; hai case trong bảng cũng trả NONE khi gửi trực tiếp cùng 5 ứng viên sang Python. Chạy lại toàn bộ 8 mô tả qua `AdaptiveMaterialSearchService` với default mới (exact-only) cho **8 MODEL_NONE**, không có model unavailable/fallback. Điều này ngăn auto-fill các đáp án sai trong shortlist của lượt kiểm tra này; không suy ra catalog chắc chắn không có đáp án từ việc NONE thắng trong một shortlist. Truy hồi, coverage của index và nhãn đối chiếu vẫn cần được đánh giá riêng. Request gRPC hiện chỉ gửi description, chưa có đơn vị hóa đơn; khác đơn vị Mét/Cái cũng không tự được model sửa thành conversion hợp lệ.

Chẩn đoán read-only có thể chạy lại trong Engine bằng `AdaptiveCatalogSmokeTest`, opt-in `-Dcatalog.smoke.enabled=true`, truyền `-Dcatalog.smoke.input=<json>` và `-Dcatalog.smoke.output=<json>`. Input gồm `sourceId`, `companyId`, `queries`; policy tùy chọn qua `catalog.smoke.policy`, mặc định exact-only. Test đọc read alias hiện có, không tạo/xóa index hoặc ghi DB; alias expansion được tắt để tránh đọc DB nghiệp vụ. Report có raw input/candidates để kiểm tra cục bộ, chỉ lưu trong `reports/` hoặc `target/` được Git ignore, không đưa dữ liệu tenant vào source.
