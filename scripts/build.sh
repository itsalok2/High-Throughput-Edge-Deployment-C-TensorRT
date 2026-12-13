#!/usr/bin/env bash
set -euo pipefail

# Optional per-laptop overrides (git-ignored), e.g. TENSORRT_DIR=/opt/tensorrt
if [[ -f ".env.local" ]]; then
  set -a
  source .env.local
  set +a
fi

PRESET="${1:-auto}"

# Auto-pick Debian 13 (GCC 14 + nvcc GCC 13) preset on RTX 3050 if gcc-13 exists and g++ is 14+
if [[ "$PRESET" == "auto" ]]; then
  CXX_MAJOR="$(g++ -dumpversion 2>/dev/null | cut -d. -f1 || echo 0)"
  if [[ "$CXX_MAJOR" -ge 14 ]] && command -v g++-13 >/dev/null 2>&1; then
    PRESET="rtx3050"
  fi
fi

echo "[*] Configuring with preset: ${PRESET}"
cmake --preset "${PRESET}"
cmake --build --preset "${PRESET}" -j"$(nproc)"
