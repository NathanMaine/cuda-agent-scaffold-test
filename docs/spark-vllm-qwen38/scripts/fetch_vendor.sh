#!/usr/bin/env bash
# Clone the MiaAI-Lab serving recipe into vendor/ (or update it if present).
set -euo pipefail
cd "$(dirname "$0")/.."

VENDOR_DIR="vendor/Qwen3.8-27B-DGX-Spark-RTX-6000"
REPO_URL="https://github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-RTX-6000.git"

if [[ -d "${VENDOR_DIR}/.git" ]]; then
  echo "vendor repo present; pulling latest"
  git -C "${VENDOR_DIR}" pull --ff-only
else
  mkdir -p vendor
  git clone --depth 1 "${REPO_URL}" "${VENDOR_DIR}"
fi

chmod +x "${VENDOR_DIR}"/*.sh
echo "vendored at ${VENDOR_DIR} ($(git -C "${VENDOR_DIR}" rev-parse --short HEAD))"
