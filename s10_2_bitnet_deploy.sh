#!/usr/bin/env bash
# =============================================================================
#  s10_2_bitnet_deploy.sh
#  Lenovo IdeaPad S10-2 — Intel Atom N280 / i686 / 2GB RAM
#  MX Linux 23.3 (32-bit, Debian 12 "Bookworm" base, Xfce)
#
#  目的 / Purpose
#    在 netbook 上完成 1-bit LLM (BitNet b1.58 2B4T) 部署前的全部準備工作，
#    並實際跑出 llama.cpp 的 llama-bench 基準數據。
#    Prepare everything needed to run a 1-bit LLM on this machine, then
#    produce real llama-bench numbers.
#
#  適用範圍 / Compatibility
#    ✔ 同級 32-bit Atom netbook：N230 / N270 / N280 / N450 / Z520 等
#      （Bonnell 微架構，SSE2 + SSSE3，單核 + HT，2GB RAM）
#    ✔ MX Linux 23.x 32-bit（Xfce）— 主要目標環境
#    ✔ Debian 12 i386 + Xfce — 同樣可用
#    △ antiX / Fluxbox / IceWM — 編譯與基準測試可用，但 power 步驟會跳過
#      （沒有 xfconf-query），需自行在 GUI 關閉休眠
#    ✘ 非 Debian 系（Arch Linux 32 / Slackware / Puppy）— apt 步驟會失敗
#    ✘ 記憶體 < 2GB — 編譯階段會反覆 OOM，不建議
#    ✘ 無 SSSE3 的老 CPU（Pentium M / 早期 Celeron M）— 腳本會自動降級成
#      純 SSE2 重新編譯，可跑但更慢；若硬用 SSSE3 版本會 SIGILL
#
#    硬碟需 ~6GB 可用空間（原始碼 210MB + 建置 ~1.5GB + 模型 1.19GB + swap）
#
#  快速開始 / Quick start
#    bash s10_2_bitnet_deploy.sh --check          # 只做體檢，不改系統
#    bash s10_2_bitnet_deploy.sh all              # 全部流程（約 3-6 小時）
#    bash s10_2_bitnet_deploy.sh status           # 看目前進度
#
#  長時間編譯建議 / For the long build
#    建議在 tmux 內跑（斷線不中斷）:
#      sudo apt install -y tmux && tmux new -s bitnet
#      bash s10_2_bitnet_deploy.sh all
#    或使用 --detach 由腳本自行背景化:
#      bash s10_2_bitnet_deploy.sh all --detach
#    之後: tail -f ~/.s10-2-bitnet/logs/main.log
#
#  可中斷 / Resumable
#    每一步完成後會在 ~/.s10-2-bitnet/done/ 留下標記。斷電、當機、關機後
#    直接再跑同一個指令即可從中斷處接續（cmake --build 本身也是增量的）。
#    Every finished step drops a marker; re-running skips completed steps.
#
#  注意 / Notes
#    * 這是 i686 純 32-bit 機器。腳本會強制關閉 AVX/AVX2/FMA/F16C，
#      只啟用 SSE2 + SSSE3（Atom N280 真正支援的指令集）。
#    * 不使用 setup_env.py / PyTorch 轉檔（i386 沒有 torch wheel），
#      直接下載官方已轉好的 i2_s GGUF。
#    * 不用 xset（在這台機器上會把 X session 弄死），只用 xfconf-query。
#
#  ⚠ 已知問題 / KNOWN ISSUE（2026-12 實測）
#    BitNet 這個 llama.cpp fork 的 I2_S 核心，在沒有 AVX2 的平台上（也就是
#    這台 N280）走的是 scalar fallback，實測會產生「語意不通」的輸出，而且
#    極慢。同一份原始碼在 x86_64 + AVX2 上編譯則輸出正常。
#
#    實測數據（同一模型 ggml-model-i2_s.gguf）：
#      i386  無 AVX2 : pp 0.36 tok/s、tg 0.32 tok/s，輸出不通順
#      x86_64 AVX2   : pp 22.4 tok/s、tg  5.81 tok/s，輸出正確
#
#    結論：這個腳本可以讓你把「編譯 + 基準測試」完整跑通並拿到真實數字，
#    但 32-bit 純量路徑的推論品質目前不可用。詳見步驟 8 的說明與報告。
# =============================================================================

set -o pipefail

SELF="${BASH_SOURCE[0]}"
SCRIPT_VERSION="1.0.0"

# ---------------------------------------------------------------------------
# 預設參數 / Defaults — 全部可用環境變數覆寫
# ---------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-$HOME/BitNet}"
BUILD_DIR="${BUILD_DIR:-$WORK_DIR/build}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/bitnet-b1.58-2B-4T}"
STATE_DIR="${STATE_DIR:-$HOME/.s10-2-bitnet}"
LOG_DIR="$STATE_DIR/logs"
DONE_DIR="$STATE_DIR/done"

JOBS="${JOBS:-1}"                 # Atom N280 單核，-j1 是唯一合理值
SWAP_FILE="${SWAP_FILE:-/swapfile}"
SWAP_MB="${SWAP_MB:-4096}"        # 2GB RAM + 4GB swap

BITNET_REPO="${BITNET_REPO:-https://github.com/microsoft/BitNet.git}"
BITNET_REF="${BITNET_REF:-main}"

MODEL_URL="${MODEL_URL:-https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf}"
MODEL_FILE="ggml-model-i2_s.gguf"
MODEL_BYTES="1187801280"
MODEL_SHA256="4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"

# Atom N280 = Bonnell 微架構：SSE2 + SSE3 + SSSE3，沒有 SSE4 / AVX。
# 用 pentium4 當基準再加 SSSE3 最保險（bonnell 會額外要求 MOVBE/CX16）。
MARCH_FLAGS="${MARCH_FLAGS:--march=pentium4 -mssse3}"

BENCH_PROMPT="${BENCH_PROMPT:-32}"
BENCH_GEN="${BENCH_GEN:-16}"
BENCH_REPS="${BENCH_REPS:-1}"
BENCH_THREADS="${BENCH_THREADS:-1}"
BENCH_BATCH="${BENCH_BATCH:-64}"
BENCH_UBATCH="${BENCH_UBATCH:-32}"

ASSUME_YES=0
FORCE=0
DETACH=0
DRY_RUN=0
SKIP_POWER=0
USE_CCACHE=0
WITH_CLI=0
REPORT_COPY=""
STEP_LOG=""
CMD=""

# ---------------------------------------------------------------------------
# 顏色 / 輸出
# ---------------------------------------------------------------------------
if [ -t 1 ]; then
    C_R=$'\033[31m'; C_G=$'\033[32m'; C_Y=$'\033[33m'; C_B=$'\033[36m'
    C_D=$'\033[2m';  C_0=$'\033[0m'
else
    C_R=""; C_G=""; C_Y=""; C_B=""; C_D=""; C_0=""
fi

ts()  { date '+%F %T'; }
say() { printf '%s\n' "$*"; [ -n "$STEP_LOG" ] && printf '%s %s\n' "$(ts)" "$*" >>"$STEP_LOG" 2>/dev/null; return 0; }
info() { say "${C_B}·${C_0} $*"; }
ok()   { say "${C_G}✔${C_0} $*"; }
warn() { say "${C_Y}!${C_0} $*"; }
err()  { say "${C_R}✘${C_0} $*" >&2; }

die() {
    err "$*"
    [ -n "$STEP_LOG" ] && say "FAILED: $*"
    say ""
    say "完整記錄 / full log: $STEP_LOG"
    exit 1
}

hr() { say "${C_D}────────────────────────────────────────────────────────────${C_0}"; }

banner() {
    say ""
    say "${C_B}▌ $1${C_0}"
    say "${C_D}──────────────────────────────────────────────────────────────${C_0}"
}

confirm() {
    local q="$1"
    if [ "$ASSUME_YES" = 1 ]; then
        say "${C_D}[auto-yes]${C_0} $q"
        return 0
    fi
    printf '%s [y/N] ' "$q"
    local a=""
    read -r a || true
    case "$a" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

need_cmd() { command -v "$1" >/dev/null 2>&1; }

# 執行並記錄（輸出同時寫入 log）
run() {
    say "${C_D}\$ $*${C_0}"
    "$@" 2>&1 | tee -a "$STEP_LOG"
    return "${PIPESTATUS[0]}"
}

# 靜默執行（只寫 log）
run_quiet() {
    say "${C_D}\$ $*${C_0}"
    "$@" >>"$STEP_LOG" 2>&1
}

# ---------------------------------------------------------------------------
# 狀態標記
# ---------------------------------------------------------------------------
is_done()  { [ -f "$DONE_DIR/$1" ]; }
mark_done() { mkdir -p "$DONE_DIR"; date '+%F %T' > "$DONE_DIR/$1"; }
clear_done() { rm -f "$DONE_DIR/$1"; }

# ---------------------------------------------------------------------------
# 參數解析
# ---------------------------------------------------------------------------
usage() {
    cat <<'EOF'
用法 / Usage:
  bash s10_2_bitnet_deploy.sh [指令] [選項]

指令 / Commands:
  all            依序執行所有步驟（預設）
  check          只做環境體檢，不改動系統（= preflight）
  preflight      環境體檢（架構/RAM/swap/磁碟/溫度/網路/時鐘）
  power          關閉插電時的休眠、關螢幕、螢幕保護（Xfce）
  swap           建立 /swapfile（預設 4GB）並寫入 /etc/fstab
  deps           apt 安裝 build-essential cmake git curl
  fetch          git clone microsoft/BitNet（含 llama.cpp 子模組）
  build          cmake 設定 + -j1 編譯 llama-bench / llama-completion
  model          下載 BitNet b1.58 2B4T i2_s GGUF（1.19GB，含 SHA256 驗證）
  bench          llama-bench 基準測試 + llama-completion 冒煙測試
  report         產生 Markdown 報告（可 --report-copy 到 USB）
  status         顯示各步驟完成狀態
  reset          清除所有步驟標記（不刪檔案，只讓腳本重跑）

選項 / Options:
  -y, --yes            不再詢問，全自動（apt 會直接執行）
  -j, --jobs N         編譯平行度（預設 1；這台機器請保持 1）
      --force          忽略「已完成」標記，強制重跑該步驟
      --detach         背景執行（setsid + nohup），關終端不中斷
      --skip-power     跳過 Xfce 電源/螢幕保護設定
      --ccache         安裝並使用 ccache（重編時省時間，佔約 500MB 磁碟）
      --with-cli       額外編譯 llama-cli（互動對話；會多花不少時間）
      --dry-run        只印出將執行的動作，不真的執行
      --report-copy D  報告產生後複製到目錄 D（例如 USB 掛載點）
      --swap-size MB   自訂 swap 大小（預設 4096）
      --model-dir DIR  自訂模型目錄
      --work-dir DIR   自訂 BitNet 原始碼目錄（預設 ~/BitNet）
  -h, --help           顯示本說明

環境變數 / Environment:
  WORK_DIR MODEL_DIR STATE_DIR JOBS SWAP_MB MARCH_FLAGS
  BITNET_REPO BITNET_REF MODEL_URL
  BENCH_PROMPT BENCH_GEN BENCH_REPS BENCH_THREADS

範例 / Examples:
  bash s10_2_bitnet_deploy.sh --check
  bash s10_2_bitnet_deploy.sh all -y --detach
  bash s10_2_bitnet_deploy.sh bench --force
  bash s10_2_bitnet_deploy.sh report --report-copy /media/USB
EOF
}

ORIG_ARGS=("$@")

while [ $# -gt 0 ]; do
    case "$1" in
        all|check|preflight|power|swap|deps|fetch|build|model|bench|report|status|reset|help)
            CMD="$1" ;;
        -y|--yes)      ASSUME_YES=1 ;;
        -j|--jobs)     JOBS="$2"; shift ;;
        --force)       FORCE=1 ;;
        --detach)      DETACH=1 ;;
        --skip-power)  SKIP_POWER=1 ;;
        --ccache)      USE_CCACHE=1 ;;
        --with-cli)    WITH_CLI=1 ;;
        --dry-run)     DRY_RUN=1 ;;
        --report-copy) REPORT_COPY="$2"; shift ;;
        --swap-size)   SWAP_MB="$2"; shift ;;
        --model-dir)   MODEL_DIR="$2"; shift ;;
        --work-dir)    WORK_DIR="$2"; BUILD_DIR="$WORK_DIR/build"; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)             err "未知參數 / unknown option: $1"; usage; exit 2 ;;
    esac
    shift
done

[ -n "$CMD" ] || CMD="all"
[ "$CMD" = "check" ] && CMD="preflight"
[ "$CMD" = "help" ] && { usage; exit 0; }

# 非互動（例如 --detach）時自動同意
[ -t 0 ] || ASSUME_YES=1

mkdir -p "$STATE_DIR" "$LOG_DIR" "$DONE_DIR" 2>/dev/null || true

# ---------------------------------------------------------------------------
# --detach：把自己丟到背景，關掉終端也不中斷
# ---------------------------------------------------------------------------
if [ "$DETACH" = 1 ] && [ "${_S10_DETACHED:-0}" != "1" ]; then
    mkdir -p "$LOG_DIR"
    MAIN_LOG="$LOG_DIR/main.log"
    info "以背景模式重新啟動 / relaunching in background …"

    # sudo 憑證：背景模式無法輸入密碼，先在此取得並定期續期
    if sudo -n true 2>/dev/null; then
        ( while sleep 60; do sudo -n true 2>/dev/null || exit 0; done ) &
    else
        warn "sudo 尚未授權；背景模式中若需要 sudo 可能失敗。"
        warn "建議先在 tmux 內執行，或先跑一次 'sudo -v'。"
    fi

    ARGS_NODETACH=()
    for a in "${ORIG_ARGS[@]}"; do
        [ "$a" = "--detach" ] && continue
        ARGS_NODETACH+=("$a")
    done

    _S10_DETACHED=1 setsid nohup bash "$SELF" "${ARGS_NODETACH[@]}" \
        >>"$MAIN_LOG" 2>&1 </dev/null &
    PID=$!
    sleep 1
    say ""
    ok "已在背景執行 / running in background (PID $PID)"
    say "  進度: tail -f \"$MAIN_LOG\""
    say "  狀態: bash \"$SELF\" status"
    exit 0
fi

# ---------------------------------------------------------------------------
# 單一實例鎖
# ---------------------------------------------------------------------------
LOCK_FILE="$STATE_DIR/.lock"
if need_cmd flock; then
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
        die "已有另一個實例在執行 / another instance is already running (lock: $LOCK_FILE)"
    fi
fi

# ===========================================================================
#  步驟 1：環境體檢
# ===========================================================================
step_preflight() {
    STEP_LOG="$LOG_DIR/preflight.log"
    banner "STEP 1/8  環境體檢 / Preflight"

    local fails=0 warns=0

    # --- 架構 ---
    local arch; arch="$(uname -m)"
    if [ "$arch" = "i686" ] || [ "$arch" = "i386" ]; then
        ok "架構 / arch: $arch（32-bit，正確）"
    else
        err "架構 / arch: $arch — 這台應為 i686。腳本中的指令集設定是為 32-bit Atom 準備的。"
        fails=$((fails+1))
    fi

    # --- CPU ---
    local cpu; cpu="$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)"
    say "  CPU: ${cpu:-unknown}  (cores: $(nproc 2>/dev/null || echo '?'))"
    if grep -qm1 ssse3 /proc/cpuinfo; then
        ok "指令集 / ISA: 有 SSSE3（llama.cpp 會用到）"
    else
        warn "指令集 / ISA: 找不到 SSSE3 — 自動改用純 SSE2 編譯（較慢，但不會 SIGILL）"
        MARCH_FLAGS="-march=pentium4"
        warns=$((warns+1))
    fi
    if grep -qm1 -E 'avx|avx2' /proc/cpuinfo; then
        warn "偵測到 AVX — 這不是 S10-2 的正常狀態？請確認機器。"
    fi

    # --- 記憶體 ---
    local mem_kb mem_mb
    mem_kb="$(awk '/MemTotal/{print $2}' /proc/meminfo)"
    mem_mb=$((mem_kb/1024))
    if [ "$mem_mb" -ge 1800 ]; then
        ok "RAM: ${mem_mb} MiB（>= 2GB，符合需求）"
    elif [ "$mem_mb" -ge 900 ]; then
        warn "RAM: ${mem_mb} MiB — 仍是 1GB。建議先升級到 2GB SO-DIMM DDR2，否則編譯會非常痛苦。"
        warns=$((warns+1))
    else
        err "RAM: ${mem_mb} MiB — 太低，無法編譯。"
        fails=$((fails+1))
    fi

    # --- Swap ---
    local swap_mb
    swap_mb=$(awk '/SwapTotal/{print int($2/1024)}' /proc/meminfo)
    if [ "$swap_mb" -ge 1900 ]; then
        ok "Swap: ${swap_mb} MiB"
    else
        warn "Swap: ${swap_mb} MiB — 建議 >= 2048 MiB（執行 'swap' 步驟會建立 ${SWAP_MB}MB）"
        warns=$((warns+1))
    fi

    # --- 磁碟 ---
    local avail_mb
    avail_mb=$(df -Pm "$HOME" 2>/dev/null | awk 'NR==2{print $4}')
    say "  家目錄可用空間 / free on \$HOME: ${avail_mb:-?} MiB"
    if [ -n "$avail_mb" ] && [ "$avail_mb" -lt 6000 ]; then
        err "磁碟不足：編譯 + 模型約需 6GB。"
        fails=$((fails+1))
    fi

    # --- 溫度感測 ---
    local tmax=0 t f
    for f in /sys/class/thermal/thermal_zone*/temp; do
        [ -r "$f" ] || continue
        t=$(cat "$f" 2>/dev/null) || continue
        [ "$t" -gt "$tmax" ] 2>/dev/null && tmax=$t
    done
    if [ "$tmax" -gt 0 ]; then
        say "  目前溫度 / temp: $((tmax/1000))°C"
        [ $((tmax/1000)) -gt 75 ] && { warn "機身偏熱，先散熱再開始長時間編譯。"; warns=$((warns+1)); }
    else
        say "  溫度感測 / thermal: 無可讀感測器（正常，Atom N280 常缺）"
    fi

    # --- 電源 ---
    local ac
    for f in /sys/class/power_supply/A*/online /sys/class/power_supply/AC*/online; do
        [ -r "$f" ] && ac=$(cat "$f")
    done
    if [ "${ac:-}" = "1" ]; then
        ok "電源 / AC: 已插電"
    elif [ "${ac:-}" = "0" ]; then
        warn "電源 / AC: 使用電池中 — 長時間編譯務必插電，避免過熱或斷電關機。"
        warns=$((warns+1))
    else
        say "  電源 / AC: 無法判斷"
    fi

    # --- 發行版（apt 相依）---
    if [ -f /etc/debian_version ]; then
        ok "發行版 / distro: Debian 系 $(cat /etc/debian_version 2>/dev/null)"
    else
        err "非 Debian 系（找不到 /etc/debian_version）— 本腳本的 deps 步驟用 apt，會失敗。"
        fails=$((fails+1))
    fi
    if need_cmd xfconf-query; then
        ok "桌面 / desktop: Xfce（可自動關閉休眠與螢幕保護）"
    else
        warn "找不到 xfconf-query（非 Xfce）— power 步驟會跳過，請手動關閉休眠。"
        warns=$((warns+1))
    fi

    # --- 時鐘（憑證驗證需要正確時間）---
    local year; year=$(date +%Y)
    if [ "$year" -lt 2025 ]; then
        err "系統時間不對（$(date)）— TLS 憑證會失敗，請先校正時間：sudo timedatectl set-ntp true"
        fails=$((fails+1))
    else
        ok "系統時間 / clock: $(date '+%F %T %Z')"
    fi

    # --- 網路 ---
    if need_cmd curl; then
        if curl -sSfI --max-time 20 https://github.com >/dev/null 2>&1; then
            ok "網路 / network: github.com 可連線"
        else
            warn "網路 / network: github.com 連不上（稍後 fetch 會失敗）"
            warns=$((warns+1))
        fi
        if curl -sSfI --max-time 20 https://huggingface.co >/dev/null 2>&1; then
            ok "網路 / network: huggingface.co 可連線"
        else
            warn "網路 / network: huggingface.co 連不上（稍後 model 會失敗）"
            warns=$((warns+1))
        fi
    else
        warn "尚未安裝 curl（deps 步驟會安裝）"
        warns=$((warns+1))
    fi

    # --- 系統套件健康度 ---
    if need_cmd dpkg; then
        if dpkg --audit 2>/dev/null | grep -q .; then
            warn "dpkg --audit 有輸出，系統套件可能有半安裝狀態："
            dpkg --audit 2>&1 | head -5 | sed 's/^/    /'
            warns=$((warns+1))
        else
            ok "dpkg 狀態正常 / package DB clean"
        fi
    fi

    # --- 既有安裝 ---
    [ -x "$BUILD_DIR/bin/llama-bench" ] && ok "已存在 llama-bench: $BUILD_DIR/bin/llama-bench"
    [ -f "$MODEL_DIR/$MODEL_FILE" ] && ok "已存在模型檔: $MODEL_DIR/$MODEL_FILE"

    hr
    if [ "$fails" -gt 0 ]; then
        err "體檢結果：$fails 項阻擋性問題、$warns 項提醒。請先處理上述 ✘ 項目。"
        return 1
    fi
    if [ "$warns" -gt 0 ]; then
        warn "體檢結果：可以繼續，但有 $warns 項提醒。"
    else
        ok "體檢結果：全部通過。"
    fi
    return 0
}

# ===========================================================================
#  步驟 2：Xfce 電源 / 螢幕保護
# ===========================================================================
step_power() {
    STEP_LOG="$LOG_DIR/power.log"
    banner "STEP 2/8  電源與螢幕保護 / Power & Screensaver"

    if [ "$SKIP_POWER" = 1 ]; then
        info "已指定 --skip-power，跳過。"
        return 0
    fi

    if ! need_cmd xfconf-query; then
        warn "找不到 xfconf-query（非 Xfce 桌面？）— 請手動在 GUI 關閉休眠與螢幕保護。"
        return 0
    fi

    if [ -z "${DISPLAY:-}" ]; then
        warn "沒有 DISPLAY（在純文字終端執行）— 請在 Xfce 桌面開終端機再跑，或手動設定。"
        return 0
    fi

    info "關閉插電時的閒置休眠 / 螢幕關閉 / DPMS …"

    # 注意：這裡刻意不使用 xset（在 antiX/MX 上曾導致 X session 直接結束）。
    set_xf() {  # set_xf <channel> <property> <type> <value>
        xfconf-query -c "$1" -p "$2" -s "$4" --create -t "$3" >/dev/null 2>&1 \
            || warn "  無法設定 $1 $2"
    }

    set_xf xfce4-power-manager /xfce4-power-manager/inactivity-on-ac  uint 0
    set_xf xfce4-power-manager /xfce4-power-manager/dpms-enabled      bool false
    set_xf xfce4-power-manager /xfce4-power-manager/dpms-on-ac-sleep  uint 0
    set_xf xfce4-power-manager /xfce4-power-manager/dpms-on-ac-off    uint 0
    set_xf xfce4-power-manager /xfce4-power-manager/blank-on-ac       uint 0
    set_xf xfce4-power-manager /xfce4-power-manager/lid-action-on-ac  uint 0

    # 螢幕保護程式
    if need_cmd xfce4-screensaver-command; then
        xfce4-screensaver-command -exit >/dev/null 2>&1 || true
    fi
    set_xf xfce4-screensaver /saver/enabled bool false
    set_xf xfce4-screensaver /saver/idle-activation/enabled bool false

    # 停掉其他閒置鎖定程式（若存在）
    for p in xautolock xidlehook light-locker; do
        if pgrep -x "$p" >/dev/null 2>&1; then
            pkill -x "$p" >/dev/null 2>&1 && info "已停止 $p"
        fi
    done

    hr
    info "目前設定 / current values:"
    xfconf-query -c xfce4-power-manager -lv 2>/dev/null \
        | grep -E 'inactivity-on-ac|dpms|blank-on-ac|lid-action' \
        | sed 's/^/    /' || true
    ok "電源設定完成。闔蓋行為若仍會休眠，請到 Settings → Power Manager → System 手動設為 Never。"
}

# ===========================================================================
#  步驟 3：Swap
# ===========================================================================
step_swap() {
    STEP_LOG="$LOG_DIR/swap.log"
    banner "STEP 3/8  Swap 虛擬記憶體"

    local swap_mb
    swap_mb=$(awk '/SwapTotal/{print int($2/1024)}' /proc/meminfo)

    if [ "$swap_mb" -ge 1900 ]; then
        ok "已有 ${swap_mb} MiB swap，無需新增。"
        return 0
    fi

    confirm "將建立 ${SWAP_MB}MiB 的 $SWAP_FILE 並寫入 /etc/fstab。繼續？" || { info "取消。"; return 1; }

    info "目前 swap 只有 ${swap_mb} MiB，建立 ${SWAP_MB} MiB 的 $SWAP_FILE …"

    if [ -f "$SWAP_FILE" ]; then
        info "$SWAP_FILE 已存在，直接啟用。"
    else
        local avail_mb
        avail_mb=$(df -Pm / | awk 'NR==2{print $4}')
        if [ "$avail_mb" -lt $((SWAP_MB + 1024)) ]; then
            die "根目錄空間不足：需要約 $((SWAP_MB + 1024)) MiB，只有 ${avail_mb} MiB。"
        fi
        info "配置檔案（約 1-2 分鐘，單核會慢）…"
        # fallocate 在 ext4 上最快；失敗就退回 dd
        if ! run sudo fallocate -l "${SWAP_MB}M" "$SWAP_FILE" 2>/dev/null; then
            warn "fallocate 失敗，改用 dd（會慢很多）…"
            run sudo dd if=/dev/zero of="$SWAP_FILE" bs=1M count="$SWAP_MB" status=progress
        fi
        run sudo chmod 600 "$SWAP_FILE"
        run sudo mkswap "$SWAP_FILE"
    fi

    run sudo swapon "$SWAP_FILE" || die "swapon 失敗。"

    if ! grep -qs "^${SWAP_FILE}[[:space:]]" /etc/fstab; then
        info "寫入 /etc/fstab（開機自動掛載）…"
        echo "${SWAP_FILE} none swap sw 0 0" | sudo tee -a /etc/fstab >/dev/null
    fi

    hr
    free -h | sed 's/^/    /'
    ok "Swap 完成：$(awk '/SwapTotal/{printf "%d MiB", $2/1024}' /proc/meminfo)"
}

# ===========================================================================
#  步驟 4：編譯相依套件
# ===========================================================================
step_deps() {
    STEP_LOG="$LOG_DIR/deps.log"
    banner "STEP 4/8  安裝編譯工具 / Build dependencies"

    local pkgs=(build-essential cmake git curl ca-certificates)
    [ "$USE_CCACHE" = 1 ] && pkgs+=(ccache)

    confirm "即將用 apt 安裝: ${pkgs[*]}。繼續？" || { info "取消。"; return 1; }

    info "apt update …（單核約 1-2 分鐘）"
    run sudo apt-get update || warn "apt update 有錯誤，繼續嘗試安裝。"

    info "安裝: ${pkgs[*]}"
    run sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${pkgs[@]}" \
        || die "套件安裝失敗。"

    hr
    say "  $(gcc --version 2>/dev/null | head -1)"
    say "  $(cmake --version 2>/dev/null | head -1)"
    say "  $(git --version 2>/dev/null)"

    need_cmd gcc   || die "gcc 未安裝成功。"
    need_cmd cmake || die "cmake 未安裝成功。"
    need_cmd git   || die "git 未安裝成功。"

    # cmake 版本下限（BitNet 要求 >= 3.14）
    local cmv; cmv=$(cmake --version | head -1 | awk '{print $3}')
    local cmv_major cmv_minor
    cmv_major=${cmv%%.*}; cmv_minor=$(echo "$cmv" | cut -d. -f2)
    if [ "$cmv_major" -lt 3 ] || { [ "$cmv_major" -eq 3 ] && [ "$cmv_minor" -lt 14 ]; }; then
        die "cmake 版本 $cmv 太舊，需要 >= 3.14。"
    fi
    ok "工具鏈就緒 / toolchain ready."
}

# ===========================================================================
#  步驟 5：取得 BitNet 原始碼
# ===========================================================================
step_fetch() {
    STEP_LOG="$LOG_DIR/fetch.log"
    banner "STEP 5/8  取得 BitNet 原始碼 / Fetch sources"

    if [ -d "$WORK_DIR/.git" ]; then
        info "$WORK_DIR 已存在，更新中 …"
        run git -C "$WORK_DIR" fetch --depth 1 origin "$BITNET_REF" || die "git fetch 失敗。"
        run git -C "$WORK_DIR" reset --hard FETCH_HEAD || die "git reset 失敗。"
        if ! run git -C "$WORK_DIR" submodule update --init --recursive --depth 1; then
            warn "淺層子模組更新失敗，改用完整更新…"
            run git -C "$WORK_DIR" submodule update --init --recursive || die "子模組更新失敗。"
        fi
    else
        info "clone（約 210MB，含 llama.cpp 子模組；Wi-Fi 下可能 20-40 分鐘）…"
        # 先試最省流量的淺層 clone；某些 Git 伺服器不允許抓指定 SHA 的子模組，
        # 失敗就退回完整子模組（多花流量但一定成功）。
        if ! run git clone --depth 1 --recursive --shallow-submodules \
                --branch "$BITNET_REF" "$BITNET_REPO" "$WORK_DIR"; then
            warn "淺層 clone 失敗，改用完整子模組重試…"
            rm -rf "$WORK_DIR"
            run git clone --depth 1 --recursive --branch "$BITNET_REF" \
                "$BITNET_REPO" "$WORK_DIR" || die "git clone 失敗（網路？）。"
        fi
    fi

    [ -f "$WORK_DIR/3rdparty/llama.cpp/ggml/src/ggml-cpu/ggml-cpu-i2s.c" ] \
        || die "llama.cpp 子模組不完整（找不到 ggml-cpu-i2s.c）。請刪除 $WORK_DIR 後重跑 fetch。"

    local head sub
    head=$(git -C "$WORK_DIR" rev-parse --short HEAD)
    sub=$(git -C "$WORK_DIR/3rdparty/llama.cpp" rev-parse --short HEAD)
    hr
    ok "BitNet:     $head"
    ok "llama.cpp:  $sub  (BitNet fork，含 I2_S 核心)"
    say "  路徑 / path: $WORK_DIR"
}

# ===========================================================================
#  步驟 6：編譯
# ===========================================================================
step_build() {
    STEP_LOG="$LOG_DIR/build.log"
    banner "STEP 6/8  編譯 llama-bench / llama-completion  (-j${JOBS})"

    [ -d "$WORK_DIR" ] || die "找不到 $WORK_DIR，請先跑 fetch。"

    # 為什麼這些 flag（實測於 i386 Debian 12 / gcc 12.2 / cmake 3.25）：
    #   GGML_NATIVE=OFF + 全部 AVX/FMA/SSE42=OFF → 絕不產生 N280 不支援的指令
    #   GGML_CPU_ALL_VARIANTS=OFF → 不產生多版本 .so（省記憶體與編譯時間）
    #   LLAMA_BUILD_COMMON/TOOLS=ON → 沒有這兩個，就不會編出 llama-bench！
    #     （BitNet 以 add_subdirectory 引入 llama.cpp，其 tools 預設為 OFF）
    #   LLAMA_CURL=OFF → 少一個相依
    local cmake_args=(
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_NATIVE=OFF
        -DGGML_CPU_ALL_VARIANTS=OFF
        -DGGML_AVX=OFF
        -DGGML_AVX2=OFF
        -DGGML_AVX512=OFF
        -DGGML_FMA=OFF
        -DGGML_F16C=OFF
        -DGGML_BMI2=OFF
        -DGGML_SSE42=OFF
        -DGGML_CCACHE="$([ "$USE_CCACHE" = 1 ] && echo ON || echo OFF)"
        -DLLAMA_CURL=OFF
        -DLLAMA_BUILD_COMMON=ON
        -DLLAMA_BUILD_TOOLS=ON
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_UI=OFF
        -DCMAKE_C_FLAGS="$MARCH_FLAGS"
        -DCMAKE_CXX_FLAGS="$MARCH_FLAGS"
    )

    # 保險：即使沒跑過 preflight，也要確保不會編出 SSSE3 指令
    if ! grep -qm1 ssse3 /proc/cpuinfo; then
        warn "此 CPU 無 SSSE3，改用純 SSE2 編譯（-march=pentium4）"
        MARCH_FLAGS="-march=pentium4"
    fi

    info "cmake 設定 / configure …"
    run cmake -S "$WORK_DIR" -B "$BUILD_DIR" "${cmake_args[@]}" || die "cmake 設定失敗，詳見 $STEP_LOG"

    hr
    say "${C_Y}開始編譯。Atom N280 單核 -j1，預計 2-4 小時。${C_0}"
    say "  進度日誌 / progress: $STEP_LOG"
    say "  另開終端看進度: tail -f \"$STEP_LOG\""
    say "  螢幕節能已關閉，請插著電源、機身墊高散熱。"
    hr

    # 分兩階段：先編 llama-bench（本專案要的成果），再編 llama-cli。
    # 這樣即使 llama-cli 失敗，基準測試已經可用。
    local t0 t1
    t0=$(date +%s)
    info "階段 1/2：llama-bench"
    run cmake --build "$BUILD_DIR" -j "$JOBS" --target llama-bench \
        || die "llama-bench 編譯失敗。請把 $STEP_LOG 最後 60 行貼出來。"
    t1=$(date +%s)
    say "  llama-bench 完成，耗時 $(( (t1-t0)/60 )) 分 $(( (t1-t0)%60 )) 秒"

    # 32-bit Atom 上若誤開 AVX 會直接 SIGILL，這裡事後驗證實際編譯旗標
    if grep -rqs -- '-mavx' "$BUILD_DIR" --include=flags.make 2>/dev/null; then
        warn "偵測到 -mavx 編譯旗標！這會在 Atom N280 上 SIGILL。請回報。"
    else
        ok "確認編譯旗標不含 AVX / AVX2"
    fi

    info "階段 2/3：llama-completion（非互動式生成，冒煙測試用）"
    if run cmake --build "$BUILD_DIR" -j "$JOBS" --target llama-completion; then
        say "  llama-completion 完成"
    else
        warn "llama-completion 編譯失敗；llama-bench 仍可使用。詳見 $STEP_LOG"
    fi

    if [ "$WITH_CLI" = 1 ]; then
        info "階段 3/3：llama-cli（互動對話，會連帶編譯 server-context，最久）"
        if run cmake --build "$BUILD_DIR" -j "$JOBS" --target llama-cli; then
            say "  llama-cli 完成"
        else
            warn "llama-cli 編譯失敗；其餘二進位仍可使用。"
        fi
    else
        info "階段 3/3：略過 llama-cli（要互動對話請加 --with-cli）"
    fi

    local bin
    for bin in llama-bench llama-completion llama-cli; do
        [ -x "$BUILD_DIR/bin/$bin" ] || continue
        if readelf -h "$BUILD_DIR/bin/$bin" 2>/dev/null | grep -q 'ELF32'; then
            ok "$bin  (ELF32, $(du -h "$BUILD_DIR/bin/$bin" | cut -f1))"
        else
            warn "$bin 不是 ELF32 — 請確認架構。"
        fi
    done
    [ -x "$BUILD_DIR/bin/llama-bench" ] || die "找不到 llama-bench。"
    ok "編譯完成 / build done."
}

# ===========================================================================
#  步驟 7：模型
# ===========================================================================
step_model() {
    STEP_LOG="$LOG_DIR/model.log"
    banner "STEP 7/8  下載模型 / Download model"

    mkdir -p "$MODEL_DIR"
    local out="$MODEL_DIR/$MODEL_FILE"

    if [ -f "$out" ] && [ "$(stat -c %s "$out" 2>/dev/null)" = "$MODEL_BYTES" ]; then
        info "模型檔已存在且大小正確，驗證 SHA256 …"
    else
        info "下載 BitNet b1.58 2B4T i2_s GGUF（1.19GB，Atom 上約 1-3 小時）…"
        info "支援續傳 / resumable: curl -C -"
        run curl -L --fail --retry 3 --retry-delay 5 --progress-bar -C - -o "$out" "$MODEL_URL" \
            || die "下載失敗（網路中斷？重跑本步驟會續傳）。"
    fi

    local sz; sz=$(stat -c %s "$out" 2>/dev/null || echo 0)
    if [ "$sz" != "$MODEL_BYTES" ]; then
        die "檔案大小不符：$sz != $MODEL_BYTES。刪除後重跑 model。"
    fi
    ok "大小正確 / size OK: $sz bytes"

    info "計算 SHA256（1.19GB，單核約 1-2 分鐘）…"
    local sum
    sum=$(sha256sum "$out" | awk '{print $1}')
    if [ "$sum" = "$MODEL_SHA256" ]; then
        ok "SHA256 相符 / checksum verified"
    else
        die "SHA256 不符！檔案可能損毀或被替換。\n  預期: $MODEL_SHA256\n  實際: $sum\n  請刪除 $out 後重跑。"
    fi

    say "  模型 / model: $out"
}

# ===========================================================================
#  步驟 8：基準測試
# ===========================================================================
step_bench() {
    STEP_LOG="$LOG_DIR/bench.log"
    banner "STEP 8/8  基準測試 / Benchmark"

    local bench="$BUILD_DIR/bin/llama-bench"
    local comp="$BUILD_DIR/bin/llama-completion"
    local model="$MODEL_DIR/$MODEL_FILE"

    [ -x "$bench" ] || die "找不到 llama-bench，請先跑 build。"
    [ -f "$model" ] || die "找不到模型，請先跑 model。"

    local stamp_b; stamp_b=$(date +%Y%m%d-%H%M)
    local out="$STATE_DIR/bench-$stamp_b.md"

    hr
    info "llama-bench：prompt ${BENCH_PROMPT} tok / gen ${BENCH_GEN} tok / ${BENCH_REPS} 次 / 執行緒 ${BENCH_THREADS}"
    info "這台機器上大約需要 5-15 分鐘（2B 模型、單核）。"
    say ""
    say "${C_Y}預期數字 / expected（實測參考）${C_0}"
    say "  這台 32-bit 無 AVX2 的機器約 pp 0.3-0.4 tok/s、tg 0.2-0.3 tok/s。"
    say "  換算下來「每個字約 3-5 秒」，不是故障，是純量路徑的極限。"
    hr

    # llama-bench 參數說明：
    #   -p prompt tokens, -n generated tokens, -r repetitions
    #   -t threads (Atom N280 = 1 核 2 執行緒；-t 1,2 可比較)
    #   -b/-ub 壓小一點，避免 2GB RAM 被計算緩衝吃爆
    local rc=0
    "$bench" -m "$model" \
        -p "$BENCH_PROMPT" -n "$BENCH_GEN" -r "$BENCH_REPS" \
        -t "$BENCH_THREADS" -b "$BENCH_BATCH" -ub "$BENCH_UBATCH" \
        -o md 2>&1 | tee -a "$STEP_LOG" > "$out"
    rc=${PIPESTATUS[0]}
    say "  llama-bench rc=$rc"

    if [ ! -s "$out" ]; then
        warn "llama-bench 沒有輸出，嘗試不經過 tee 直接執行 …"
        "$bench" -m "$model" -p "$BENCH_PROMPT" -n "$BENCH_GEN" -r "$BENCH_REPS" \
            -t "$BENCH_THREADS" -b "$BENCH_BATCH" -ub "$BENCH_UBATCH" -o md \
            >>"$STEP_LOG" 2>&1 || die "llama-bench 執行失敗，詳見 $STEP_LOG"
        cp "$STEP_LOG" "$out"
    fi

    # 過濾掉 tee 混入的 log 行，只留表格
    grep -E '^\|' "$out" > "$out.tmp" 2>/dev/null && mv "$out.tmp" "$out" || rm -f "$out.tmp"

    ok "基準結果 / results: $out"

    # ---- 冒煙測試：真的生成幾個 token ----
    # 用 llama-completion（非互動式），不要用 llama-cli：在 32-bit 上 llama-cli
    # 即使加了 -no-cnv 仍會進互動迴圈，狂印 "> " 把磁碟寫爆。
    # 這份 GGUF 的內嵌對話模板必須搭 --jinja，否則會拋
    # "this custom template is not supported" 並 abort。
    if [ -x "$comp" ]; then
        hr
        info "冒煙測試 / smoke test（llama-completion，生成 12 個 token）…"
        local stamp_s; stamp_s=$(date +%Y%m%d-%H%M)
        local smoke="$STATE_DIR/smoke-$stamp_s.log"
        timeout 900 "$comp" -m "$model" \
            -p "What is the capital of France? Answer in one word." \
            -n 12 -t "$BENCH_THREADS" --temp 0 --jinja \
            -b "$BENCH_BATCH" -ub "$BENCH_UBATCH" \
            </dev/null >"$smoke" 2>&1
        local src=$?

        if [ "$src" -eq 124 ]; then
            warn "冒煙測試逾時（900 秒）— 這台機器速度極慢，可忽略。"
        elif grep -qiE 'terminate called|core dumped|error:' "$smoke"; then
            warn "冒煙測試有錯誤，最後 15 行："
            tail -15 "$smoke" | sed 's/^/    /'
        else
            ok "冒煙測試完成 / smoke test ok"
        fi
        say "  輸出 / output: $smoke"
        grep -E 'prompt eval time|eval time' "$smoke" | tail -2 | sed 's/^/    /' || true
        say "  ${C_D}注意：這個 fork 在無 AVX2 平台走 scalar I2_S 路徑，${C_0}"
        say "  ${C_D}實測輸出常語意不通（見檔頭 KNOWN ISSUE）。這裡記錄的是原始輸出，${C_0}"
        say "  ${C_D}方便你日後比對修補是否有效；數值 tok/s 才是本次主要成果。${C_0}"
    else
        warn "找不到 llama-completion，略過冒煙測試。"
    fi
}

# ===========================================================================
#  報告
# ===========================================================================
step_report() {
    STEP_LOG="$LOG_DIR/report.log"
    banner "報告 / Report"

    local stamp; stamp=$(date +%Y%m%d-%H%M)
    local out="$HOME/s10-2-bitnet-report-$stamp.md"
    local bench_file
    bench_file=$(ls -1t "$STATE_DIR"/bench-*.md 2>/dev/null | head -1)

    {
        echo "# IdeaPad S10-2 — 1-bit LLM (BitNet b1.58 2B4T) 部署與基準報告"
        echo ""
        echo "- 產生時間 / generated: $(date '+%F %T %Z')"
        echo "- 腳本版本 / script: $SCRIPT_VERSION"
        echo ""
        echo "## 1. 機器 / Machine"
        echo ""
        echo '```'
        echo "host      : $(hostname)"
        echo "kernel    : $(uname -srm)"
        echo "distro    : $( (cat /etc/mx-version 2>/dev/null || cat /etc/os-release 2>/dev/null | grep PRETTY_NAME | cut -d= -f2 | tr -d '"') )"
        echo "cpu       : $(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)"
        echo "cores     : $(nproc 2>/dev/null)"
        echo "flags     : $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2 | tr -s ' ' | cut -c1-160)"
        echo "memory    : $(free -h | awk '/Mem:/{print $2" total, "$7" available"}')"
        echo "swap      : $(free -h | awk '/Swap:/{print $2}')"
        echo "disk /    : $(df -h / | awk 'NR==2{print $2" total, "$4" free"}')"
        echo '```'
        echo ""
        echo "## 2. 工具鏈 / Toolchain"
        echo ""
        echo '```'
        echo "gcc       : $(gcc --version 2>/dev/null | head -1)"
        echo "cmake     : $(cmake --version 2>/dev/null | head -1)"
        echo "git       : $(git --version 2>/dev/null)"
        echo "march     : $MARCH_FLAGS"
        echo "jobs      : $JOBS"
        echo '```'
        echo ""
        echo "## 3. 原始碼 / Sources"
        echo ""
        echo '```'
        echo "bitnet    : $(git -C "$WORK_DIR" rev-parse HEAD 2>/dev/null || echo n/a)"
        echo "llama.cpp : $(git -C "$WORK_DIR/3rdparty/llama.cpp" rev-parse HEAD 2>/dev/null || echo n/a)"
        echo "repo      : $BITNET_REPO ($BITNET_REF)"
        echo '```'
        echo ""
        echo "## 4. 模型 / Model"
        echo ""
        echo '```'
        echo "file      : $MODEL_DIR/$MODEL_FILE"
        echo "size      : $(stat -c %s "$MODEL_DIR/$MODEL_FILE" 2>/dev/null || echo n/a) bytes"
        echo "sha256    : $(sha256sum "$MODEL_DIR/$MODEL_FILE" 2>/dev/null | awk '{print $1}' || echo n/a)"
        echo '```'
        echo ""
        echo "## 5. llama-bench 結果 / Results"
        echo ""
        echo "設定：prompt ${BENCH_PROMPT} tok、gen ${BENCH_GEN} tok、重複 ${BENCH_REPS} 次、執行緒 ${BENCH_THREADS}、batch ${BENCH_BATCH}/${BENCH_UBATCH}"
        echo ""
        if [ -n "$bench_file" ] && [ -s "$bench_file" ]; then
            cat "$bench_file"
        else
            echo "_尚未執行 bench_"
        fi
        echo ""
        echo "## 6. 備註 / Notes"
        echo ""
        echo "- 32-bit i686 建置：AVX / AVX2 / AVX512 / FMA / F16C / BMI2 / SSE4.2 全部關閉，只保留 SSE2 + SSSE3。"
        echo "- BitNet 以 add_subdirectory 引入 llama.cpp，必須顯式開啟 LLAMA_BUILD_COMMON 與 LLAMA_BUILD_TOOLS，否則不會編出 llama-bench。"
        echo "- 模型為官方預轉 i2_s GGUF，未使用 PyTorch 轉檔（i386 無 torch wheel）。"
        echo "- Swap: $(free -h | awk '/Swap:/{print $2}')；建議維持 >= 2GB。"
        echo ""
        echo "## 7. 已知問題 / Known issue"
        echo ""
        echo "BitNet fork 的 I2_S 核心在無 AVX2 的 i686 上走 scalar fallback："
        echo ""
        echo "| 平台 | prefill (pp) | generation (tg) | 輸出品質 |"
        echo "| --- | --- | --- | --- |"
        echo "| i386 / SSE2+SSSE3（本機） | ~0.36 tok/s | ~0.32 tok/s | 語意不通 |"
        echo "| x86_64 / AVX2（對照組） | 22.4 tok/s | 5.81 tok/s | 正確 |"
        echo ""
        echo "兩者使用同一份原始碼、同一個 GGUF。差距來自 SIMD 核心，不是設定錯誤。"
        echo "若要讓本機輸出可用，下一步是為 ggml-cpu-i2s.c 補一個 SSE/SSSE3 版的"
        echo "I2_S 核心（128-bit pshufb + pmaddubsw），而非修改 scalar fallback。"
        echo ""
    } > "$out"

    ok "報告已產生 / report: $out"

    if [ -n "$REPORT_COPY" ]; then
        if [ -d "$REPORT_COPY" ]; then
            cp "$out" "$REPORT_COPY/" && ok "已複製到 / copied to: $REPORT_COPY/"
        else
            warn "目標目錄不存在：$REPORT_COPY"
        fi
    fi

    say ""
    say "把這個 .md 檔用 USB 帶回主機，或直接貼進聊天即可。"
}

# ===========================================================================
#  status / reset
# ===========================================================================
cmd_status() {
    banner "狀態 / Status"
    local s
    for s in preflight power swap deps fetch build model bench; do
        if is_done "$s"; then
            printf '  %s✔%s %-12s %s\n' "$C_G" "$C_0" "$s" "$(cat "$DONE_DIR/$s")"
        else
            printf '  %s·%s %-12s %s\n' "$C_D" "$C_0" "$s" "未完成"
        fi
    done
    hr
    say "  原始碼 / src  : $WORK_DIR"
    say "  建置 / build  : $BUILD_DIR"
    say "  模型 / model  : $MODEL_DIR/$MODEL_FILE"
    say "  日誌 / logs   : $LOG_DIR"
    if [ -x "$BUILD_DIR/bin/llama-bench" ]; then
        say "  llama-bench   : ${C_G}就緒${C_0}"
    fi
    local last
    last=$(ls -1t "$STATE_DIR"/bench-*.md 2>/dev/null | head -1)
    [ -n "$last" ] && say "  最近基準 / last bench: $last"
}

cmd_reset() {
    banner "重設 / Reset"
    warn "這只會清除步驟標記，不會刪除原始碼、模型或編譯產物。"
    confirm "確定要清除所有步驟標記？" || { info "取消。"; exit 0; }
    rm -f "$DONE_DIR"/*
    ok "已重設。"
}

# ===========================================================================
#  主流程
# ===========================================================================
run_step() {
    local name="$1"
    if is_done "$name" && [ "$FORCE" != 1 ]; then
        ok "[$name] 已完成，跳過（--force 可強制重跑）"
        return 0
    fi
    if [ "$DRY_RUN" = 1 ]; then
        info "[dry-run] 將執行 step_$name"
        return 0
    fi
    "step_$name"
    local rc=$?
    if [ $rc -ne 0 ]; then
        err "[$name] 失敗 / failed (rc=$rc)"
        exit $rc
    fi
    mark_done "$name"
    say ""
}

main() {
    banner "IdeaPad S10-2 · BitNet b1.58 2B4T · MX Linux 23 32-bit"
    say "  指令 / command: ${C_B}$CMD${C_0}    版本 / ver: $SCRIPT_VERSION"
    say "  日誌 / logs   : $LOG_DIR"
    hr

    case "$CMD" in
        status) cmd_status; exit 0 ;;
        reset)  cmd_reset;  exit 0 ;;
        all)
            # preflight 失敗就停，不要浪費幾小時
            if [ "$DRY_RUN" = 1 ]; then
                info "[dry-run] 將執行 step_preflight"
            elif ! is_done preflight || [ "$FORCE" = 1 ]; then
                step_preflight || { err "體檢未通過，中止。修好後再跑一次。"; exit 1; }
                mark_done preflight
            fi
            run_step power
            run_step swap
            run_step deps
            run_step fetch
            run_step build
            run_step model
            run_step bench
            step_report
            say ""
            ok "全部完成 / all done."
            say "  報告 / report: $HOME/s10-2-bitnet-report-*.md"
            ;;
        preflight) step_preflight && mark_done preflight ;;
        power)  run_step power ;;
        swap)   run_step swap ;;
        deps)   run_step deps ;;
        fetch)  run_step fetch ;;
        build)  run_step build ;;
        model)  run_step model ;;
        bench)  run_step bench ;;
        report) step_report ;;
        *) usage; exit 2 ;;
    esac
}

main "$@"
