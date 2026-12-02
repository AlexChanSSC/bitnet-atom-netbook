# BitNet on a 2009 Atom Netbook

> 一支 shell script，把 32-bit Atom 小筆電從乾淨的 MX Linux 帶到「BitNet 編譯完成 + 跑出真實 llama.cpp 基準數據」。
> 它做得到。但推論輸出目前不可用 —— 這正是這個專案要記錄的事。

One shell script that takes a 2009-era 32-bit Atom netbook from a fresh
MX Linux install to a compiled BitNet/llama.cpp and a real `llama-bench` run.

**Status: build and benchmark work; inference output is degraded on non-AVX2 CPUs.**
See [Known issue](#已知問題--known-issue) before you invest four hours.

---

## 這是什麼 / What this is

一台 Lenovo IdeaPad S10-2（Intel Atom N280，1.66 GHz 單核 + HT，2 GB DDR2，
i686 純 32-bit）跑 MX Linux 23.3。這個 repo 只有一支腳本：

`s10_2_bitnet_deploy.sh` — 八個步驟、可中斷續跑、全程寫 log：

| # | 步驟 | 內容 |
|---|---|---|
| 1 | `preflight` | 架構、RAM、swap、磁碟、SSSE3、溫度、AC 電源、時鐘、發行版、網路 |
| 2 | `power` | 用 `xfconf-query` 關閉插電休眠／關螢幕／DPMS／螢幕保護 |
| 3 | `swap` | 建立 4 GB `/swapfile` 並寫入 `/etc/fstab` |
| 4 | `deps` | `build-essential cmake git curl ca-certificates` |
| 5 | `fetch` | clone `microsoft/BitNet`（淺層 + 子模組，失敗自動退回完整版） |
| 6 | `build` | cmake 設定 + `-j1` 編譯 `llama-bench`、`llama-completion` |
| 7 | `model` | 下載 1.19 GB `i2_s` GGUF，附 SHA256 驗證 |
| 8 | `bench` | `llama-bench` + 一次生成冒煙測試 |

跑完會產出一份 Markdown 報告（機器規格、工具鏈版本、commit、模型雜湊、bench 表格）。

---

## 實測結果 / Results

同一份原始碼、同一個模型（`ggml-model-i2_s.gguf`，2.41 B 參數，1.10 GiB）：

| 平台 | prefill (pp) | generation (tg) | 輸出品質 |
|---|---|---|---|
| i386 / SSE2+SSSE3 | 0.36 tok/s | 0.32 tok/s | 語意不通 |
| x86_64 / AVX2 | 22.4 tok/s | 5.81 tok/s | 正確 |

測試環境：i386 Debian 12 容器（gcc 12.2.0、cmake 3.25.1，與 MX 23.3 同版本）、
`llama-bench -p 32 -n 16 -r 1 -t 1 -b 64 -ub 32`。

換算到實際的 N280（1.66 GHz 對比測試機的 3.5 GHz），預估落在
**每字 5–8 秒、0.13–0.2 tok/s**。純量路徑就是這麼慢。

> 上面的數字是 2026-12 在 x86_64 主機上的 i386 容器量到的，不是 N280 實機。
> N280 實機數字請以你自己跑出來的報告為準。

---

## 已知問題 / Known issue

**這是整個專案最重要的部分，請先讀完再決定要不要花時間。**

BitNet 這個 llama.cpp fork（`isHuangXin/llama.cpp` @ `390c307`）的 I2_S 核心
只在 AVX2 / AVX-512 上有向量實作。沒有 AVX2 的機器會落到
`ggml_vec_dot_i2_i8_s_1x1` 的 scalar fallback，實測會產生語意不通的輸出。

實測到的現象：

- `ggml/src/ggml-cpu/quants.c` 的 scalar fallback 用 `i/4, 6-2*(i%4)` 解位元，
  與 `dequantize_row_i2_s` 及 AVX2 核心使用的 128 元素區塊佈局不一致；
  而且回傳值已經是修正過的 `sum((code-1)*y)`，呼叫端 `ggml-cpu.c` 又扣了一次
  `act_sums`。
- 依 dequant 的佈局重寫之後仍然錯誤（而且更慢，0.25 tok/s），代表問題比表面更深。
- 關鍵線索：**64-bit AVX2 版本在 `-b 1 -ub 1`（純 GEMV）下輸出一樣是垃圾**。
  所以 batch=1 的生成路徑本身就有問題，不是 32-bit 獨有。

尚未解決。目前的方向是替 `ggml-cpu-i2s.c` 補一個 128-bit 的 SSE/SSSE3 核心
（`_mm_shuffle_epi8` + `_mm_maddubs_epi16`，Atom 的 SSSE3 有支援），
而不是繼續修 scalar fallback。歡迎 PR。

**這支腳本能保證的是：編譯會過、benchmark 會跑完、數字是真的。**
它不保證生成品質。

---

## 需求 / Requirements

| 項目 | 需求 |
|---|---|
| CPU | 32-bit x86，i686；有 SSSE3 為佳（沒有會自動降級成純 SSE2） |
| 記憶體 | 2 GB（1 GB 會在編譯階段反覆 OOM） |
| 磁碟 | 約 6 GB 可用（原始碼 210 MB + 建置 ~1.5 GB + 模型 1.19 GB + swap） |
| 系統 | Debian 12 / MX Linux 23.x 32-bit（`apt` 系） |
| 桌面 | Xfce 為佳（`power` 步驟需要 `xfconf-query`，沒有會跳過） |
| 網路 | 能連 github.com 與 huggingface.co |

同級機器（Bonnell 微架構，行為一致）：Atom **N230 / N270 / N280 / N450 / Z520**。

不支援：非 Debian 系（Arch Linux 32、Slackware、Puppy）、Pentium M 等無 SSSE3 的
老 CPU 可跑但更慢。

---

## 用法 / Usage

```bash
# 0. 先體檢，不改動系統
bash s10_2_bitnet_deploy.sh --check

# 1. 全程自動（約 3–6 小時：編譯 2–4 h + 模型下載 1–3 h）
bash s10_2_bitnet_deploy.sh all -y

# 2. 隨時看進度
bash s10_2_bitnet_deploy.sh status
```

長時間編譯建議放進 `tmux`：

```bash
sudo apt install -y tmux
tmux new -s bitnet
bash s10_2_bitnet_deploy.sh all -y
# Ctrl-b d 離開，tmux attach -t bitnet 回來
```

或讓腳本自己背景化（關掉終端也不中斷）：

```bash
bash s10_2_bitnet_deploy.sh all -y --detach
tail -f ~/.s10-2-bitnet/logs/main.log
```

其他指令：

```bash
bash s10_2_bitnet_deploy.sh build --force     # 只重跑某一步
bash s10_2_bitnet_deploy.sh report            # 重新產生報告
bash s10_2_bitnet_deploy.sh reset             # 清除完成標記（不刪檔案）
```

常用選項：`--jobs N`（預設 1）、`--ccache`（重編時省時間）、
`--with-cli`（額外編譯互動式 `llama-cli`）、`--report-copy DIR`（報告直接寫進 USB）、
`--swap-size MB`、`--model-dir DIR`、`--work-dir DIR`。

環境變數 `BITNET_REF` 可以鎖定上游版本，長期使用建議指定 tag 或 commit。

---

## 過程中發現的兩個坑 / Two gotchas worth knowing

**① 沒有 `llama-bench` 這個 target。**

BitNet 用 `add_subdirectory` 引入 llama.cpp，而 `LLAMA_BUILD_TOOLS` 與
`LLAMA_BUILD_COMMON` 預設繼承 `LLAMA_STANDALONE=OFF`，所以只會編出
`libllama.a`，不會有任何工具二進位。必須顯式指定：

```bash
cmake -S . -B build \
  -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
```

**② `llama-cli -no-cnv` 在 32-bit 上不會結束。**

即使加了 `-no-cnv`，它仍會進入互動迴圈不斷印 `> `，五分鐘可以寫出 600 MB 的
log 把磁碟塞爆。改用非互動式的 `llama-completion`，而且這份 GGUF 的內嵌對話
模板必須加 `--jinja`，否則會拋 `this custom template is not supported` 並 abort：

```bash
timeout 900 llama-completion -m model.gguf \
  -p "What is the capital of France? Answer in one word." \
  -n 12 -t 1 --temp 0 --jinja -b 64 -ub 32 < /dev/null
```

另外，`xset s off -dpms` 在這類 netbook 上會直接把 X session 弄死，
所以 `power` 步驟只用 `xfconf-query`。

---

## 編譯參數 / Build flags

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

`GGML_NATIVE=OFF` 是關鍵：這台機器不能讓 cmake 去偵測宿主 CPU，否則會產生
含 AVX 指令的版本，在 Atom 上一執行就 SIGILL。

---

## 檔案 / Files

```
s10_2_bitnet_deploy.sh   主腳本（單檔，無其他相依）
README.md                本文件
```

執行後在 `~/.s10-2-bitnet/` 產生 `logs/`、`done/`（步驟標記）、`bench-*.md`、
`smoke-*.log`，報告則在 `~/s10-2-bitnet-report-*.md`。

---

## 授權 / License

MIT（見 `LICENSE`）。BitNet 本身為 MIT，llama.cpp 為 MIT。

## 致謝 / Credits

- [microsoft/BitNet](https://github.com/microsoft/BitNet) — bitnet.cpp 與 b1.58 2B4T 模型
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — 推論框架
- MX Linux / Debian 12 i386 — 讓 32-bit 還有安全更新到 2028
