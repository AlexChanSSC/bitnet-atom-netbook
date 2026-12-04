# BitNet on a 2009 Atom Netbook
# 在 2009 年的 Atom 小筆電上跑 BitNet

> One shell script that takes a 32-bit Atom netbook from a fresh MX Linux install to a compiled BitNet/llama.cpp and a real `llama-bench` run. It works. But the inference output is currently unusable, and documenting that is the point of this project.
>
> 一支 shell script，把 32-bit Atom 小筆電從乾淨的 MX Linux 帶到「BitNet 編譯完成 + 跑出真實 llama.cpp 基準數據」。它做得到。但推論輸出目前不可用，這正是這個專案要記錄的事。

**Status / 狀態:** build and benchmark work; inference output is degraded on non-AVX2 CPUs. Read [Known issue](#known-issue--已知問題) before you invest four hours.
建置與 benchmark 可用；在沒有 AVX2 的 CPU 上推論輸出品質不佳。投入四小時之前，請先讀[已知問題](#known-issue--已知問題)。

---

## What this is / 這是什麼

**EN:** A Lenovo IdeaPad S10-2 (Intel Atom N280, 1.66 GHz single core + HT, 2 GB DDR2, pure 32-bit i686) running MX Linux 23.x. The repo's only script is `s10_2_bitnet_deploy.sh`: eight steps, resumable, fully logged.

**中文：** 一台 Lenovo IdeaPad S10-2（Intel Atom N280，1.66 GHz 單核 + HT，2 GB DDR2，純 32-bit i686）跑 MX Linux 23.x。這個 repo 的主腳本是 `s10_2_bitnet_deploy.sh`：八個步驟、可中斷續跑、全程寫 log。

| # | Step / 步驟 | What it does / 內容 |
|---|---|---|
| 1 | `preflight` | Arch, RAM, swap, disk, SSSE3, temperature, AC power, clock, distro, network / 架構、RAM、swap、磁碟、SSSE3、溫度、AC 電源、時鐘、發行版、網路 |
| 2 | `power` | Disable sleep / screen-off / DPMS / screensaver on AC via `xfconf-query` / 用 `xfconf-query` 關閉插電休眠、關螢幕、DPMS、螢幕保護 |
| 3 | `swap` | Create a 4 GB `/swapfile` and add it to `/etc/fstab` / 建立 4 GB `/swapfile` 並寫入 `/etc/fstab` |
| 4 | `deps` | `build-essential cmake git curl ca-certificates` |
| 5 | `fetch` | Clone `microsoft/BitNet` (shallow + submodules, falls back to full clone) / clone `microsoft/BitNet`（淺層 + 子模組，失敗自動退回完整版） |
| 6 | `build` | cmake configure + `-j1` build of `llama-bench`, `llama-completion` / cmake 設定 + `-j1` 編譯 `llama-bench`、`llama-completion` |
| 7 | `model` | Download the 1.19 GB `i2_s` GGUF with SHA256 check / 下載 1.19 GB `i2_s` GGUF，附 SHA256 驗證 |
| 8 | `bench` | `llama-bench` + one generation smoke test / `llama-bench` + 一次生成冒煙測試 |

**EN:** It finishes by writing a Markdown report (machine specs, toolchain, commits, model hash, bench table).
**中文：** 跑完會產出一份 Markdown 報告（機器規格、工具鏈版本、commit、模型雜湊、bench 表格）。

---

## Results / 實測結果

**EN:** Same source, same model (`ggml-model-i2_s.gguf`, 2.41 B params, 1.10 GiB).
**中文：** 同一份原始碼、同一個模型（`ggml-model-i2_s.gguf`，2.41 B 參數，1.10 GiB）。

| Platform / 平台 | Prefill (pp) | Generation (tg) | Output quality / 輸出品質 | Source / 來源 |
|---|---|---|---|---|
| **Atom N280, real hardware / 實機** (i686, SSE2+SSSE3) | **0.03 tok/s** | **0.03 tok/s** | Unusable / 語意不通 | `bench-20261202-1507.md` |
| i386 container on x86_64 host / 容器 (SSE2+SSSE3) | 0.36 tok/s | 0.32 tok/s | Unusable / 語意不通 | container test / 容器測試 |
| **i5-4690, real hardware / 實機** (x86_64, AVX2+FMA) | **46.84 tok/s** (2 threads) / 51.58 (4 threads) | **8.46 tok/s** (2 threads) / 6.93 (4 threads) | Not tested in this run / 本次未測 | `i5-4690/bench-20261205-0727-avx2.md` |

**EN:** N280 settings: `llama-bench -p 32 -n 16 -r 1 -t 1 -b 64 -ub 32`. The container numbers come from an i386 Debian 12 container (gcc 12.2.0, cmake 3.25.1, same versions as MX 23.x) on a ~3.5 GHz x86_64 host; they are **not** N280 numbers and are roughly 10x faster than the real machine. The real N280 measured ~0.03 tok/s, i.e. about 30+ seconds per token. An earlier estimate of 0.13-0.2 tok/s in this README was too optimistic and has been replaced by the measurement.

**中文：** N280 設定：`llama-bench -p 32 -n 16 -r 1 -t 1 -b 64 -ub 32`。容器數字來自 x86_64 主機（約 3.5 GHz）上的 i386 Debian 12 容器（gcc 12.2.0、cmake 3.25.1，與 MX 23.x 同版本），**不是** N280 實機，速度約為實機的 10 倍。N280 實測約 0.03 tok/s，也就是每個 token 要 30 秒以上。先前 README 預估的 0.13–0.2 tok/s 太樂觀，已改為實測值。

**EN:** The i5-4690 row is a measurement on real hardware: `llama-bench -p 512 -n 128 -t 2,4 -r 3`, BitNet `0b341e5` + llama.cpp `390c307`, built with `GGML_NATIVE=OFF` and AVX/AVX2/FMA/F16C/BMI2 on, same model file (sha256 `4221b252…c2162`). Hermes and Chrome were running during the test, so the 4-thread pp512 figure (±5.42) is noisy. Its settings (pp512/tg128) differ from the N280 run (pp32/tg16), so the rows are not like-for-like. This row replaces an earlier "x86_64 / AVX2: 22.4 / 5.81 tok/s" entry whose original output could not be found. Output quality on AVX2 was not re-checked in this run.

**中文：** i5-4690 一列是實機實測：`llama-bench -p 512 -n 128 -t 2,4 -r 3`，BitNet `0b341e5` + llama.cpp `390c307`，以 `GGML_NATIVE=OFF` 並開啟 AVX/AVX2/FMA/F16C/BMI2 編譯，使用同一個模型檔（sha256 `4221b252…c2162`）。測試時 Hermes 和 Chrome 都開著，所以 4 執行緒的 pp512（±5.42）誤差偏大。它的測試設定（pp512/tg128）與 N280（pp32/tg16）不同，兩列不能直接等同比較。這一列取代了先前「x86_64 / AVX2：22.4 / 5.81 tok/s」的紀錄，該紀錄的原始輸出已找不到。本次沒有重新檢查 AVX2 的輸出品質。

Reports are generated on the machine itself, see `s10-2-bitnet-report-20261202-1603.md`. / 報告由機器本身產生，見 `s10-2-bitnet-report-20261202-1603.md`。

---

## Desktop i5 comparison / 桌機 i5 對照

**EN:** For scale, a plain llama.cpp `llama-bench` on an i5-2400 (Sandy Bridge, AVX only, no AVX2/FMA), 4 threads, Qwen2.5-1.5B Q4_K_M: **pp512 22.06 t/s, tg128 8.83 t/s**. This is a different model and runtime from the BitNet runs above, so it is a hardware reference, not a like-for-like comparison. Raw table: [`i5-2400/bench-20260810-i5-2400.md`](i5-2400/bench-20260810-i5-2400.md). For the i5-4690 (AVX2) BitNet run, see `i5-4690/bench-20261205-0727-avx2.md`.

**中文：** 作為對照，i5-2400（Sandy Bridge，僅 AVX、無 AVX2/FMA）4 執行緒跑 Qwen2.5-1.5B Q4_K_M 的 `llama-bench`：**pp512 22.06 t/s、tg128 8.83 t/s**。模型與執行環境都和上面的 BitNet 不同，所以只是硬體參考，不是同條件比較。原始表格見 [`i5-2400/bench-20260810-i5-2400.md`](i5-2400/bench-20260810-i5-2400.md)。i5-4690（AVX2）的 BitNet 測試見 `i5-4690/bench-20261205-0727-avx2.md`。

Reproduce / 重現：

```bash
VARIANT=avx  bash i5-2400/i5_llama_bench.sh   # i5-2400: AVX only / 僅 AVX
VARIANT=avx2 bash i5-2400/i5_llama_bench.sh   # i5-4690: AVX2 + FMA
```

---

## Known issue / 已知問題

**This is the most important part of the project. Read it before spending time.**
**這是整個專案最重要的部分，請先讀完再決定要不要花時間。**

**EN:** The BitNet llama.cpp fork (`isHuangXin/llama.cpp` @ `390c307`) only has vectorised I2_S kernels for AVX2 / AVX-512. Machines without AVX2 fall back to the scalar `ggml_vec_dot_i2_i8_s_1x1`, which in testing produces incoherent output.

**中文：** BitNet 這個 llama.cpp fork（`isHuangXin/llama.cpp` @ `390c307`）的 I2_S 核心只在 AVX2 / AVX-512 上有向量實作。沒有 AVX2 的機器會落到 `ggml_vec_dot_i2_i8_s_1x1` 的 scalar fallback，實測會產生語意不通的輸出。

Observations / 實測到的現象：

- The scalar fallback in `ggml/src/ggml-cpu/quants.c` unpacks bits with `i/4, 6-2*(i%4)`, which does not match the 128-element block layout used by `dequantize_row_i2_s` and the AVX2 kernel. Its return value is already the corrected `sum((code-1)*y)`, yet the caller in `ggml-cpu.c` subtracts `act_sums` again.
  `ggml/src/ggml-cpu/quants.c` 的 scalar fallback 用 `i/4, 6-2*(i%4)` 解位元，與 `dequantize_row_i2_s` 及 AVX2 核心使用的 128 元素區塊佈局不一致；而且回傳值已經是修正過的 `sum((code-1)*y)`，呼叫端 `ggml-cpu.c` 又扣了一次 `act_sums`。
- Rewriting it to follow the dequant layout was still wrong (and slower, 0.25 tok/s), so the problem is deeper than it looks.
  依 dequant 的佈局重寫之後仍然錯誤（而且更慢，0.25 tok/s），代表問題比表面更深。
- Key clue: **the 64-bit AVX2 build also outputs garbage with `-b 1 -ub 1` (pure GEMV).** So the batch=1 generation path itself is broken; it is not specific to 32-bit. This is why the AVX2 row above is only trusted in default batch mode.
  關鍵線索：**64-bit AVX2 版本在 `-b 1 -ub 1`（純 GEMV）下輸出一樣是垃圾。** 所以 batch=1 的生成路徑本身就有問題，不是 32-bit 獨有；這也是上表 AVX2 一列只在預設 batch 模式下視為正確的原因。

Unresolved. The current direction is to add a 128-bit SSE/SSSE3 kernel to `ggml-cpu-i2s.c` (`_mm_shuffle_epi8` + `_mm_maddubs_epi16`, both available on Atom's SSSE3) instead of fixing the scalar fallback. PRs welcome.
尚未解決。目前的方向是替 `ggml-cpu-i2s.c` 補一個 128-bit 的 SSE/SSSE3 核心（`_mm_shuffle_epi8` + `_mm_maddubs_epi16`，Atom 的 SSSE3 有支援），而不是繼續修 scalar fallback。歡迎 PR。

**What the script guarantees: it compiles, the benchmark completes, the numbers are real. It does not guarantee generation quality.**
**這支腳本能保證的是：編譯會過、benchmark 會跑完、數字是真的。它不保證生成品質。**

---

## Requirements / 需求

| Item / 項目 | Requirement / 需求 |
|---|---|
| CPU | 32-bit x86, i686; SSSE3 preferred (falls back to plain SSE2) / 32-bit x86，i686；有 SSSE3 為佳（沒有會自動降級成純 SSE2） |
| RAM / 記憶體 | 2 GB (1 GB repeatedly OOMs during build / 1 GB 會在編譯階段反覆 OOM) |
| Disk / 磁碟 | ~6 GB free (source 210 MB + build ~1.5 GB + model 1.19 GB + swap) / 約 6 GB 可用 |
| OS / 系統 | Debian 12 / MX Linux 23.x 32-bit (`apt`-based / `apt` 系) |
| Desktop / 桌面 | Xfce preferred; `power` step needs `xfconf-query` and is skipped otherwise / Xfce 為佳，`power` 步驟需要 `xfconf-query`，沒有會跳過 |
| Network / 網路 | Reach github.com and huggingface.co / 能連 github.com 與 huggingface.co |

Same-class machines (Bonnell microarchitecture, same behaviour) / 同級機器（Bonnell 微架構，行為一致）：Atom **N230 / N270 / N280 / N450 / Z520**.

Not supported / 不支援：non-Debian distros (Arch Linux 32, Slackware, Puppy) / 非 Debian 系。CPUs without SSSE3 such as Pentium M run, but slower / Pentium M 等無 SSSE3 的老 CPU 可跑但更慢。

---

## Usage / 用法

```bash
# 0. Dry check, changes nothing / 先體檢，不改動系統
bash s10_2_bitnet_deploy.sh --check

# 1. Fully automatic, ~3-6 h (build 2-4 h + model download 1-3 h)
#    全程自動（約 3–6 小時：編譯 2–4 h + 模型下載 1–3 h）
bash s10_2_bitnet_deploy.sh all -y

# 2. Check progress any time / 隨時看進度
bash s10_2_bitnet_deploy.sh status
```

For the long build, use `tmux` / 長時間編譯建議放進 `tmux`：

```bash
sudo apt install -y tmux
tmux new -s bitnet
bash s10_2_bitnet_deploy.sh all -y
# Ctrl-b d to detach, tmux attach -t bitnet to return
# Ctrl-b d 離開，tmux attach -t bitnet 回來
```

Or let the script detach itself (survives closing the terminal) / 或讓腳本自己背景化（關掉終端也不中斷）：

```bash
bash s10_2_bitnet_deploy.sh all -y --detach
tail -f ~/.s10-2-bitnet/logs/main.log
```

Other commands / 其他指令：

```bash
bash s10_2_bitnet_deploy.sh build --force     # rerun one step / 只重跑某一步
bash s10_2_bitnet_deploy.sh report            # regenerate report / 重新產生報告
bash s10_2_bitnet_deploy.sh reset             # clear done markers (keeps files) / 清除完成標記（不刪檔案）
```

Options / 常用選項：`--jobs N` (default 1 / 預設 1), `--ccache` (faster rebuilds / 重編時省時間), `--with-cli` (also build interactive `llama-cli` / 額外編譯互動式 `llama-cli`), `--report-copy DIR` (write the report straight to a USB stick / 報告直接寫進 USB), `--swap-size MB`, `--model-dir DIR`, `--work-dir DIR`.

The `BITNET_REF` environment variable pins the upstream version; use a tag or commit for long-term use.
環境變數 `BITNET_REF` 可以鎖定上游版本，長期使用建議指定 tag 或 commit。

---

## Two gotchas / 過程中發現的兩個坑

**1. There is no `llama-bench` target by default. / 沒有 `llama-bench` 這個 target。**

**EN:** BitNet pulls in llama.cpp via `add_subdirectory`, so `LLAMA_BUILD_TOOLS` and `LLAMA_BUILD_COMMON` inherit `LLAMA_STANDALONE=OFF`. You only get `libllama.a` and no tool binaries. Enable them explicitly:
**中文：** BitNet 用 `add_subdirectory` 引入 llama.cpp，所以 `LLAMA_BUILD_TOOLS` 與 `LLAMA_BUILD_COMMON` 預設繼承 `LLAMA_STANDALONE=OFF`，只會編出 `libllama.a`，不會有任何工具二進位。必須顯式指定：

```bash
cmake -S . -B build \
  -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
```

**2. `llama-cli -no-cnv` never exits on 32-bit. / `llama-cli -no-cnv` 在 32-bit 上不會結束。**

**EN:** Even with `-no-cnv` it enters the interactive loop and keeps printing `> `; five minutes can write a 600 MB log and fill the disk. Use the non-interactive `llama-completion` instead, and add `--jinja` because this GGUF's embedded chat template otherwise aborts with `this custom template is not supported`:
**中文：** 即使加了 `-no-cnv`，它仍會進入互動迴圈不斷印 `> `，五分鐘可以寫出 600 MB 的 log 把磁碟塞爆。改用非互動式的 `llama-completion`，而且這份 GGUF 的內嵌對話模板必須加 `--jinja`，否則會拋 `this custom template is not supported` 並 abort：

```bash
timeout 900 llama-completion -m model.gguf \
  -p "What is the capital of France? Answer in one word." \
  -n 12 -t 1 --temp 0 --jinja -b 64 -ub 32 < /dev/null
```

Also: `xset s off -dpms` kills the X session on this class of netbook, so the `power` step uses `xfconf-query` only.
另外，`xset s off -dpms` 在這類 netbook 上會直接把 X session 弄死，所以 `power` 步驟只用 `xfconf-query`。

---

## Build flags / 編譯參數

```bash
cmake -S "$WORK_DIR" -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
  -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
  -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_SSE42=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_C_FLAGS="-march=pentium4 -mssse3" \
  -DCMAKE_CXX_FLAGS="-march=pentium4 -mssse3"
```

**EN:** `GGML_NATIVE=OFF` is the key: the build host's CPU must not be auto-detected, otherwise cmake emits AVX instructions and the binary dies with SIGILL on the Atom.
**中文：** `GGML_NATIVE=OFF` 是關鍵：這台機器不能讓 cmake 去偵測宿主 CPU，否則會產生含 AVX 指令的版本，在 Atom 上一執行就 SIGILL。

---

## Files / 檔案

```
s10_2_bitnet_deploy.sh                    main script, single file, no other deps / 主腳本（單檔，無其他相依）
bench-20261202-1507.md                    raw llama-bench table from the N280 / N280 實機 llama-bench 原始表格
s10-2-bitnet-report-20261202-1603.md      full generated report from the N280 / N280 實機完整報告
README.md                                 this file / 本文件
LICENSE                                   MIT
```

After a run, `~/.s10-2-bitnet/` contains `logs/`, `done/` (step markers), `bench-*.md` and `smoke-*.log`; the report is at `~/s10-2-bitnet-report-*.md`.
執行後在 `~/.s10-2-bitnet/` 產生 `logs/`、`done/`（步驟標記）、`bench-*.md`、`smoke-*.log`，報告則在 `~/s10-2-bitnet-report-*.md`。

---

## License / 授權

MIT (see `LICENSE`). BitNet and llama.cpp are both MIT. / MIT（見 `LICENSE`）。BitNet 本身為 MIT，llama.cpp 為 MIT。

## Credits / 致謝

- [microsoft/BitNet](https://github.com/microsoft/BitNet): bitnet.cpp and the b1.58 2B4T model / bitnet.cpp 與 b1.58 2B4T 模型
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp): inference framework / 推論框架
- MX Linux / Debian 12 i386: keeps 32-bit supported with security updates until 2028 / 讓 32-bit 還有安全更新到 2028
