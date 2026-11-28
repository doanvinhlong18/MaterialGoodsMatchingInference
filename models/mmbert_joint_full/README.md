# mmBERT joint full

Model fine-tuned của project, đặt tại `models/mmbert_joint_full/`. Runtime phải đọc từ thư mục này qua đường dẫn cấu hình; không phụ thuộc thư mục bên ngoài project.

Ngày chuẩn bị: 2026-11-27. Đã copy và đối chiếu SHA-256 cả 6 file với nguồn `D:\My Space\mmbert_joint_full`; 5 checksum được kê trong `teacher.json` cũng đều khớp.

## Các file cần có khi chạy

| File | Vai trò | Git |
| --- | --- | --- |
| `config.json` | Cấu hình backbone ModernBERT | Metadata nhỏ, có thể track |
| `matcher.json` | Kiến trúc joint, marker IDs và token limit | Metadata nhỏ, có thể track |
| `matcher.pt` | Toàn bộ state dict fine-tuned, khoảng 1.23 GB | Git ignore |
| `teacher.json` | Nguồn gốc và checksum checkpoint | Metadata nhỏ, có thể track |
| `tokenizer.json` | Tokenizer và vocabulary, khoảng 34.4 MB | Git ignore |
| `tokenizer_config.json` | Cấu hình tokenizer và special tokens | Metadata nhỏ, có thể track |

`model-manifest.json` nhận diện chính xác cả 6 file. Một checkout Git mới cần nhận thêm `matcher.pt` và `tokenizer.json` từ cùng bundle model; xác minh checksum trước khi phục vụ. Không thay bằng model pretrained cùng tên. Không tự tải model trên request path.

## Contract đã xác minh

- Backbone: `jhu-clsp/mmBERT-base`, revision `c5955035435e2bf121cde7f3c8863ef52ff35d82`.
- Kiến trúc: `joint_marker_pooling.v1`, full fine-tuning, epoch 3.
- Input: một query và **đúng 5 candidates**, format `Name: ... | Unit: ...`.
- Output: 6 logits, thứ tự `[c1, c2, c3, c4, c5, NONE]`; dùng softmax trên cả 6.
- `joint_max_length=492`; packer gốc tạo tối đa 489 tokens.
- Không đủ 5 candidates: không tự thêm dummy hoặc lặp lại candidate.
- Dùng custom `Matcher`; thư mục không phải một Hugging Face model có thể chạy trực tiếp bằng TEI.

Model đã được chuyển sang project Python độc lập `MaterialGoodsMatchingInference` ngày 2026-11-27. Runtime đọc model ở project này; Engine Java chỉ sử dụng API HTTP. Phiên bản khảo sát chạy với Transformers 5.3.0 / PyTorch 2.15.0+cpu; runtime server được khóa dependency riêng và kiểm chứng lại bằng smoke test.

Xem [cách chạy server](../../README.md) và [hướng dẫn tích hợp Engine](../../../MaterialGoodsMatchingEngine/docs/adaptive-matching-runbook.md).
