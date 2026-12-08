# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Dota · 1 người: Phùng Quang Trà (MSSV 2A202604094) · Máy: laptop AMD Ryzen 7 8745H, ~20 GB RAM (Windows báo 19,8 GB), iGPU Radeon 780M (Vulkan), Windows 11 · Engine + phiên bản: llama.cpp b12977 (llama-server, bản build win-vulkan-x64)
Model: Qwen3-0.6B (model nhỏ để chạy trọn lab; đề bài dùng Qwen3-8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977, bản Vulkan) với **Qwen3-0.6B-Q8_0**, `-np 4`, prompt đặt khối system + tool cố định ở đầu (bố cục A). Ở SLO TTFT p95 ≤ 2 s, knee của `-np 4` là **2.68** req/s (`-np 1` và `-np 2`: 2.144), goodput cao nhất 1.87 req/s; đổi lại ITL p50 tăng từ 14 ms (`-np 1`) lên 44 ms, vẫn dưới SLO 100 ms. Q8_0 qua gate; Q4_K_M nhanh hơn 34 % ở decode nhưng **trượt** cả cửa 1 (top-1 84,66 % < 85 %) lẫn cửa 3 (tụt 5/30 câu), nên không ship Q4_K_M.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.68 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × số byte mỗi phần tử (f16: 2 byte). Qwen3-0.6B và 1.7B: 114688 B (28 × 8 × 128); 4B và 8B: 147456 B (36 × 8 × 128); 14B: 163840 B (40 × 8 × 128).

Đối chiếu với llama-server (`-v`, `-c 4096`, Qwen3-0.6B-Q8_0, KV nằm trên Vulkan0): f16 tính 448,00 MiB, server báo 448,00 MiB; KV q8_0 238,00 / 238,00 MiB; KV q4_0 126,00 / 126,00 MiB (hai kiểu lượng tử chạy với `-fa on`, tính 34/32 và 18/32 byte mỗi phần tử: khối 32 phần tử kèm một scale fp16). Lệch 0 %: Qwen3 là attention chuẩn (GQA), mọi layer đều là full attention, không có sliding window hay layer tuyến tính, nên công thức đúng nguyên.

## 2 · Thứ tự prompt

Dự đoán (ghi 08/12/2026 17:46, trước khi đo): B chậm hơn A nhiều, khoảng 10 lần, vì đổi token giờ ở đầu làm mất prefix cache; `--cache-reuse 256` cứu được B, kéo TTFT của B gần về mức A.

Đo 20 lượt mỗi biến thể (lượt khởi động không tính), `-np 1`, `-c 8192`, Qwen3-0.6B-Q4_K_M (bản mặc định của script, giống GV). TTFT trung vị: A **47** ms (cache_n trung vị 2990, chỉ tính lại 42 token: giờ và câu hỏi); B reuse 0 **1409** ms (cache_n 14, tính lại 3018 token); B reuse 256 **1595** ms (cache_n 14). B chậm hơn A khoảng 30 lần. `--cache-reuse 256` **không** cứu được B: cache_n vẫn là 14 (chỉ khớp phần đầu trước dòng giờ), và TTFT không giảm (trung vị còn cao hơn 186 ms; giá trị nhỏ nhất của hai bên gần như bằng nhau, 1375 và 1376 ms).

So với dự đoán: sai cả hai nửa. Mức chênh lớn hơn dự đoán (khoảng 30 lần chứ không phải 10 lần): A chỉ tính lại khoảng 42 token nên TTFT của A gần như toàn là chi phí cố định, còn B tính lại cả khoảng 3000 token mỗi lượt. Và reuse không cứu được B: theo README (dẫn `tools/server/server-context.cpp` của b12977), vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên một token giờ đã đổi ở đầu chặn mọi khớp phía sau. Số đo khớp với giải thích đó: cache_n dừng ở 14 với cả reuse 0 lẫn 256.

Thí nghiệm `--trim-demo` cho thấy reuse dùng để làm gì: prompt mới *bỏ* đoạn ghi chú ở đầu (giống cắt lịch sử). Với reuse 0, server tính lại 3000 token (1456 ms, cache_n 3); với reuse 256, server lấy 3002 token từ cache và chỉ tính 1 token (178 ms). A có một lượt chậm bất thường (657 ms, kéo TTFT trung bình lên 81 ms), nên so bằng trung vị.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo: file sửa lần cuối 17:42, số đo lúc 18:49): mean KLD ≤ 0,10; trùng token đầu ≥ 85 %; tụt điểm tiếng Việt ≤ 5 điểm % so với BF16. Lý do: KLD và top-1 như vậy giữ phân phối token gần bản 16 bit; tụt ≤ 5 điểm (khoảng 1–2 câu trên 30) là mức nhiễu chấp nhận được với tập 30 task.

Tốc độ đo bằng `llama-bench` (pp512, tg128), lặp 5 lần, chạy trên Radeon 780M (Vulkan). KLD đo bằng `llama-perplexity --kl-divergence` so với base logits do chúng tôi tự tính từ bản BF16 (16 chunk × 512 token, cùng `-c 512` cho mọi bản).

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | PPL Q/base | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 158.1 ± 2.4 | 3584 ± 25 | 0.0572 | 84.66 | 1.035 | 16 | trượt (cửa 1: top-1 < 85 %; cửa 3: tụt 16,7 điểm) |
| Qwen3-0.6B-Q8_0 | 0.60 | 117.6 ± 0.7 | 3762 ± 11 | 0.0014 | 97.16 | 0.999 | 22 | qua |
| Qwen3-0.6B-BF16 | 1.12 | 66.2 ± 0.4 | 1410 ± 3 | 0 (mốc) | 100 | 1.000 | 21 | qua (mốc) |

Q4_K_M trượt cả hai cửa. Mean KLD 0,057 vẫn dưới ngưỡng 0,10, nhưng token đầu chỉ trùng 84,66 % (sát ngưỡng 85 %), và trên task tiếng Việt Q4_K_M được 16/30, so với 21/30 của BF16. Cửa 3 cho tín hiệu rõ hơn cửa 1. Q8_0 qua gate và được 22/30, hơn BF16 một câu; 30 câu không đủ để phân biệt chênh ±1 (12/30 câu cho kết quả khác nhau giữa các bản).

Quant tăng tốc decode: 66,2 → 117,6 → 158,1 t/s (BF16 → Q8_0 → Q4_K_M), khớp với việc decode bị giới hạn bởi băng thông bộ nhớ (file nhỏ hơn thì mỗi token đọc ít byte hơn). Prefill thì chỉ khớp một nửa với README: từ Q8_0 xuống Q4_K_M, prefill không nhanh hơn (3762 → 3584 t/s, chậm hơn 5 %), đúng như README nói; nhưng từ BF16 lên Q8_0, prefill nhanh hơn 2,7 lần (1410 → 3762 t/s), khác với số của GV trên M4 (BF16 1538 so với Q8_0 1897 t/s, GV coi chênh lệch đó là nhiễu do máy nóng). Chúng tôi đoán kernel BF16 của backend Vulkan trên iGPU 780M chậm hơn kernel cho các bản lượng tử, nhưng chưa kiểm chứng (chưa thử bản F16 hay backend CPU).

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO (ghi 08/12/2026 17:46, trước khi đo): TTFT p95 ≤ 2 s, ITL ≤ 100 ms.

Tải open-loop Poisson với Qwen3-0.6B-Q8_0 (bản qua gate). Mỗi mức rate có 20 request, và mọi mức, mọi `-np` dùng cùng một chuỗi đến (seed 22). Các mức rate bằng 0,5 … 2 × tốc độ một request chạy một mình (1 / 0,47 s ≈ 2,14 req/s). Mỗi request có prompt khoảng 3k token, với prefix chung đã nằm trong cache của mọi slot nhờ warm-up, và 32 token output (`ignore_eos`). `-c` = 4096 × `-np`. Knee là rate cao nhất có p95 TTFT ≤ 2 s mà hàng chờ chưa dài ra.

| rate (req/s) | p95 TTFT `-np 1` (s) | `-np 2` (s) | `-np 4` (s) |
|---|---|---|---|
| 1.072 | 0.83 | 0.73 | 0.94 |
| 1.608 | 1.07 | 0.93 | 1.10 |
| 2.144 | 1.50 | 1.12 | 1.17 |
| 2.68 | 2.40 | 2.18 | 1.80 |
| 3.216 | 3.10 (hàng chờ dài ra) | 2.85 (hàng chờ dài ra) | 2.25 (hàng chờ dài ra) |
| 4.288 | 4.40 (hàng chờ dài ra) | 4.84 (hàng chờ dài ra) | 3.26 (hàng chờ dài ra) |
| **knee** | **2.144** | **2.144** | **2.68** |
| goodput cao nhất (req/s) | 1.81 | 1.86 | 1.87 |
| ITL p50 lúc tải nhẹ → tại knee (ms) | 14 → 14 | 21 → 24 | 27 → 44 |
| ITL p95 lớn nhất (ms) | 15 | 29 | 58 |

`-np 4` có knee cao nhất (2.68 req/s, cao hơn một bậc so với 2.144 của `-np 1` và `-np 2`). Nhưng thêm slot gần như không tăng sức phục vụ: số request xong mỗi giây bão hoà quanh 2,0–2,2 req/s ở cả ba mức `-np`, và goodput cao nhất chỉ tăng khoảng 4 % (1,81 → 1,87). Knee tăng vì với nhiều slot, request mới bắt đầu prefill ngay chứ không phải xếp hàng sau cả một request, nên TTFT thấp hơn dù mỗi bước decode chậm hơn. Giá phải trả là ITL: p50 tăng từ 14 ms lên 44 ms (gấp khoảng 3 lần) tại knee, p95 tới 58 ms. Vẫn dưới SLO 100 ms, nhưng một câu trả lời 32 token mất khoảng 1,4 s để stream xong thay vì khoảng 0,45 s; câu trả lời dài hơn thì chênh lệch càng lớn. Một request chạy một mình cũng có TTFT cao hơn khi thêm slot (0,05 → 0,18 → 0,24 s).

![Knee](../results/sweep.svg)

## Giới hạn

- **Model 0,6B, không phải 8B của đề.** Với 8B, mỗi request lâu hơn nhiều nên knee sẽ thấp hơn hẳn, và thứ tự các `-np` có thể khác. Chưa đo bản 8B: lúc đo, bản 8B chưa tải xong, và task 3 với 8B còn cần file base logits .kld của GV.
- **Knee của `-np 4` chỉ hơn một bậc trên lưới rate, với 20 request mỗi mức.** p95 của 20 giá trị là giá trị thứ 19, và mỗi mức chỉ đo một lần. Knee thật nằm giữa hai bậc (2,68–3,216 req/s với `-np 4`, 2,144–2,68 với `-np 1` và `-np 2`). Đo lại với lưới mịn hơn có thể cho thứ tự khác.
- **Máy:** laptop Windows 11 đang chạy VS Code và các app khác trong lúc đo; lúc kiểm tra sau khi đo, máy cắm sạc và dùng chế độ nguồn High performance. iGPU dùng chung RAM với CPU. Các task 2–4 đo tuần tự từ sau 17:46 đến 18:57; lượt tải model 8B được tạm dừng trong thời gian đó để không làm nhiễu số đo.
- **Chất lượng:** base logits do chúng tôi tự tính từ bản BF16 (không phải file của GV), tập văn bản KLD nhỏ (16 chunk × 512 token, văn bản LogiX tự sinh). 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn (Q8_0 hơn BF16 một câu là nhiễu). Cửa 2 (context dài) chưa đo.
- **Prefill BF16 chậm trên Vulkan** mới là phỏng đoán, chưa kiểm chứng.
- **Task 2 đo bằng Q4_K_M** (mặc định của script), còn bản khuyến nghị là Q8_0. Hiệu ứng bố cục (cache_n) không phụ thuộc bản quant, nhưng TTFT tuyệt đối với Q8_0 sẽ hơi khác.
- **Sửa starter cho Windows:** `servekit/server.py` tắt llama-server bằng `terminate()` thay cho SIGINT (Python trên Windows không gửi được SIGINT), và tìm `llama-server.exe` trong `LLAMA_BIN_DIR`. Mỗi lần đo vẫn khởi động một server mới nên số đo không bị ảnh hưởng. Mọi lệnh chạy với `PYTHONUTF8=1`.

## Cách chạy lại

PowerShell trên Windows, llama.cpp b12977 bản `win-vulkan-x64`. Đúng các lệnh đã chạy để ra số trong báo cáo này:

```powershell
$env:PYTHONUTF8 = "1"
$env:LLAMA_BIN_DIR = "<thư mục chứa llama-server.exe>"
python tools/get_models.py --tier smoke        # Qwen3-0.6B BF16, rồi llama-quantize ra Q8_0 và Q4_K_M
python steps/1_kv.py --model models/Qwen3-0.6B-Q8_0.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0 q4_0
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf --trim-demo
python steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-BF16.gguf --base-model models/Qwen3-0.6B-BF16.gguf --chunks 16 --repeats 5
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --slo-ttft 2 --slo-itl 0.1
python verify.py
```

Cờ đầy đủ của từng lần chạy llama-server nằm trong trường `argv` của `results/kv.json`, `results/prompt_order.json` và `results/sweep.json`. Task 3 gọi `llama-bench -p 512 -n 128 -r 5` và `llama-perplexity --kl-divergence -c 512 --chunks 16`.
