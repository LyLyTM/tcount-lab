# tcount-lab

Mô phỏng chính xác quy mô nhỏ của tối ưu T-count trên bảng chẵn lẻ (parity
table): khử Gauss GF(2) đóng gói bit, bỏ cột theo phụ thuộc nullspace, và
chọn cặp ứng viên (candidate pair) có phân vùng hash.

## Nguồn cảm hứng và phạm vi tái dựng

Bài báo: *Multi-GPU Acceleration of Large-Scale T-Count Optimization* —
Kento Ueda, Jun Doi (arXiv:2612.34038, nộp 21/12/2026,
https://arxiv.org/abs/2612.34038v1). Chỉ đọc abstract, chưa đọc toàn văn.
Abstract công bố: bảng chẵn lẻ của bộ nhân GF(2^256) có 458.752 cột, 117
vòng lặp chung, 4→16 GPU giảm thời gian trung bình mỗi vòng từ 84,45 s
xuống 35,80 s (speedup 2,36x), nullspace solver nhanh 2,56x và
candidate-selection kernel nhanh 1,78x. Các số liệu đó là của tác giả,
chưa được tái lập ở đây.

Tái dựng tường minh của lab này: bảng chẵn lẻ là đa tập các cột
`c_j ∈ GF(2)^n` lưu dạng bitmask nguyên; mỗi cột ứng một cổng T trên chẵn
lẻ đó nên T-count là số cột. Hai cơ chế chính xác được mô hình hoá:

- **Phụ thuộc nullspace**: tập con cột XOR bằng 0 thì một cột là XOR của
  phần còn lại, bỏ được mà giữ nguyên span. Lặp lại tới khi độc lập tuyến
  tính. Bảng nhân GF(2^k) thu nhỏ (k² cột đơn thức `a_i·b_j`, k hàng đầu
  ra) đóng vai bảng GF(2^256) của abstract.
- **Chọn cặp ứng viên**: phép gộp `(a, b) → (a^b, b)` khả nghịch, giữ span
  và số cột, có ích khi giảm tổng trọng lượng Hamming (proxy chi phí
  CNOT). Kernel phải tìm cặp tốt nhất; lab so bản vật chất hoá mọi ứng
  viên với bản chỉ lưu chỉ số cặp, tái sinh ứng viên theo từng subset
  phân vùng bằng hash của giá trị XOR.

## Phát hiện chính (kiểm chứng bằng test + benchmark)

- **Số cột bỏ được là bất biến**: mọi chiến lược bỏ đều kết thúc đúng
  `rank` cột, tức bỏ đúng `m − rank` (nullity) cột. Bảng nhân GF(2^k):
  rank = k, bỏ được k²−k cột (k=8: 64→8). Thứ tự bỏ không đổi T-count
  cuối, chỉ đổi trọng lượng còn lại.
- **Bỏ cột nặng nhất trong phụ thuộc = cơ sở trọng lượng tối thiểu**:
  khớp oracle vét cạn trên census bảng ngẫu nhiên và bảng nhân (k=4:
  trọng lượng sống sót 4 = tối ưu, trong khi bỏ cột nhẹ nhất cho 7, gấp
  1,75 lần; bảng ngẫu nhiên 8×20 bỏ-nhẹ-nhất nặng hơn tối ưu 13–24 đơn
  vị trọng lượng). Đây là greedy đối ngẫu của matroid: chọn cột sống sót
  theo trọng lượng tăng dần cũng cho cùng tối ưu.
- **Phân vùng hash theo XOR sụp trên bảng có cấu trúc**: giá trị XOR của
  bảng k hàng chỉ có tối đa 2^k giá trị phân biệt (bảng nhân k=6: 630 cặp
  nhưng chỉ 44 XOR phân biệt), nên 16 subset hash có subset rỗng và
  subset lớn nhất 86; bảng ngẫu nhiên 16×64 (1.992/2.016 XOR phân biệt)
  cân bằng 101–148. Kết quả cặp tốt nhất (kể cả tie-breaking) giống hệt
  bản vật chất hoá trong mọi trường hợp, đỉnh bộ nhớ ứng viên giảm từ
  toàn bộ cặp xuống subset lớn nhất, đổi lại phải tái sinh đúng số cặp
  ứng viên và vẫn lưu một mục chỉ số cho mỗi cặp.
- **Ở quy mô abstract, vật chất hoá là không thể**: 458.752 cột cho
  105.226.469.376 cặp ứng viên; ở 16 byte/cặp là 1,68 TB, chỉ lưu chỉ số
  8 byte/cặp vẫn 0,84 TB — nên phân vùng/tái sinh là bắt buộc chứ không
  phải tối ưu tuỳ chọn, và ngay cả chỉ số cũng phải phân tán.
- **Gộp cặp greedy chạm sàn trọng lượng trên bảng nhân nhưng kẹt trên
  bảng ngẫu nhiên**: trọng lượng cuối bằng đúng rank (sàn dưới: mỗi cột
  khác 0 nặng ≥ 1) với k²−k cột bị đưa về 0, nhưng cần nhiều bước gộp hơn
  số cột bị zero hoá (k=4: 15 bước cho 12 cột zero). Bảng ngẫu nhiên 6×6
  greedy kẹt ở 11–12 trong khi BFS sâu 5 đã thấy 9–10: cực tiểu cục bộ
  thật, không phải giới hạn độ sâu.
- **Đóng gói bit cho hệ số đúng bằng bề rộng cột**: RREF nullspace đếm
  phép toán chính xác cho tỉ lệ per-bit/packed = m (64 cột → 64x, 256 cột
  → 256x), nên lợi thế của solver đóng gói tăng tuyến tính theo số cột.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 benchmarks/benchmark.py         # 8 bảng số liệu
```

Thư viện chuẩn thuần, Python ≥ 3.10.

## English summary

Exact small-scale simulation of parity-table T-count optimization inspired
by arXiv:2612.34038 (abstract only). Columns are GF(2)^n bitmasks; T-count
is the column count. Findings: exactly `m − rank` columns are droppable via
nullspace dependencies regardless of order (GF(2^k) multiplier table:
k² → k); dropping the heaviest column of each dependency yields the
minimum-weight surviving basis (verified against brute force), while
dropping the lightest can cost 1.75x the weight; hash-partitioning
candidate pairs by XOR value collapses on structured tables (630 pairs,
44 distinct XORs, empty subsets) but stays balanced on random tables, with
identical best-pair results; at the abstract's 458,752-column scale there
are 105,226,469,376 candidate pairs (1.68 TB materialised at 16 B/pair), so
partitioning/regeneration is mandatory; greedy pair merging reaches the
rank weight floor on multiplier tables but stalls in local minima on
random ones; bit-packed RREF beats per-bit elimination by exactly the
column width. 21 unit tests, 8 benchmark tables, standard library only.
