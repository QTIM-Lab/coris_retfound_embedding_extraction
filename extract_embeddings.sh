#!/usr/bin/env bash
set -euo pipefail

# Input CSV: one .j2k path per row in the first column. Header row is optional.
# Example:
#   path
#   /path/to/images/scan_0001.j2k
#   /path/to/images/scan_0002.j2k
#   /path/to/images/scan_0003.j2k

CSV="/path/to/j2k_list.csv"
OUTPUT_DIR="/path/to/embeddings_out"

# Set to "--clahe" only if the training PNGs were converted with --clahe.
CLAHE=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python "${SCRIPT_DIR}/extract_embeddings.py" \
    --csv "${CSV}" \
    --output_dir "${OUTPUT_DIR}" \
    ${CLAHE}