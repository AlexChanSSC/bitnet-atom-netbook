#!/usr/bin/env bash
# i5_llama_bench.sh - reproducible llama.cpp llama-bench for Sandy Bridge / Haswell desktops
# 可重現的 llama.cpp llama-bench 腳本（Sandy Bridge i5-2400 / Haswell i5-4690）
#
# Usage / 用法:
#   VARIANT=avx  bash i5_llama_bench.sh    # AVX only (i5-2400, or force-limit an i5-4690)
#   VARIANT=avx2 bash i5_llama_bench.sh    # AVX2 + FMA (i5-4690)
#
# Env / 環境變數: LLAMA_DIR, MODEL_DIR, THREADS (default 2,4), JOBS (default nproc)
set -euo pipefail

VARIANT="${VARIANT:-avx}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
THREADS="${THREADS:-2,4}"
JOBS="${JOBS:-$(nproc)}"
MODEL="$MODEL_DIR/qwen2.5-1.5b-instruct-q4_k_m.gguf"
URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
BUILD="$LLAMA_DIR/build-$VARIANT"
OUT="$(dirname "$(readlink -f "$0")")/bench-$(date +%Y%m%d-%H%M)-$VARIANT.md"

case "$VARIANT" in
  avx)  SIMD=(-DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF) ;;
  avx2) SIMD=(-DGGML_AVX=ON -DGGML_AVX2=ON  -DGGML_FMA=ON  -DGGML_F16C=ON) ;;
  *) echo "VARIANT must be avx or avx2" >&2; exit 1 ;;
esac

[ -d "$LLAMA_DIR" ] || { echo "Missing $LLAMA_DIR (git clone https://github.com/ggml-org/llama.cpp)" >&2; exit 1; }

# 1. Check CPU supports what we ask for / 檢查 CPU 指令集
if [ "$VARIANT" = avx2 ] && ! grep -qw avx2 /proc/cpuinfo; then
  echo "This CPU has no AVX2; use VARIANT=avx" >&2; exit 1
fi

# 2. Configure + build. GGML_NATIVE=OFF so the flags above are really what gets used
#    (with NATIVE=ON, -march=native silently re-enables AVX2 on a Haswell).
#    GGML_NATIVE=OFF 才能確保只用上面指定的指令集。
cmake -S "$LLAMA_DIR" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CUDA=OFF "${SIMD[@]}"
cmake --build "$BUILD" --config Release -j"$JOBS" --target llama-bench

# 3. Model / 模型
mkdir -p "$MODEL_DIR"
if [ ! -s "$MODEL" ]; then
  wget -O "$MODEL" "$URL"
fi
ls -l "$MODEL"

# 4. Benchmark + report / 跑分並產生報告
{
  echo "# llama-bench $VARIANT - $(date '+%F %T')"
  echo
  echo '```'
  echo "cpu    : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
  echo "ram    : $(free -h | awk '/Mem:/{print $2}')"
  echo "build  : $(git -C "$LLAMA_DIR" log -1 --format='%h' 2>/dev/null || echo unknown) ($VARIANT)"
  echo "model  : $(basename "$MODEL")"
  echo '```'
  echo
  "$BUILD/bin/llama-bench" -m "$MODEL" -p 512 -n 128 -t "$THREADS" -o md
} 2>&1 | tee "$OUT"

echo "Report saved: $OUT"
