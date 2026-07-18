#!/usr/bin/env bash
# Downloads the Heart Disease UCI dataset (Cleveland processed subset)
# Source: https://archive.ics.uci.edu/dataset/45/heart+disease
# The full archive (with 4 sites) is also captured for completeness.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DIR="${SCRIPT_DIR}/raw"
mkdir -p "${RAW_DIR}"

BASE="https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease"

echo "[download] Fetching Heart Disease dataset into ${RAW_DIR}"
for file in processed.cleveland.data processed.hungarian.data \
            processed.switzerland.data processed.va.data heart-disease.names; do
  if [[ -s "${RAW_DIR}/${file}" ]]; then
    echo "  - ${file} already present, skipping"
  else
    echo "  - downloading ${file}"
    curl --fail --silent --show-error --location \
         --output "${RAW_DIR}/${file}" "${BASE}/${file}"
  fi
done

echo "[download] Done. Files in ${RAW_DIR}:"
ls -lh "${RAW_DIR}"
