#!/usr/bin/env bash
# Run eval.py on every predictions_guided_family_<f>_lambda_<l>.csv file.

SAMPLES_DIR="results/sequences"
FAMILIES=(0 1 2)
LAMBDAS=(0.1 0.25 0.5 0.75)

failed=()

for family in "${FAMILIES[@]}"; do
  for lambda in "${LAMBDAS[@]}"; do
    file="${SAMPLES_DIR}/predictions_guided_family_${family}_lambda_${lambda}.csv"

    if [[ ! -f "$file" ]]; then
      echo "Skipping (not found): $file"
      continue
    fi

    echo "=== Evaluating family=${family} lambda=${lambda} ==="
    if ! uv run --group eval python eval/eval.py --samples "$file" --fold; then
      echo "FAILED: $file"
      failed+=("$file")
    fi
  done
done

if (( ${#failed[@]} > 0 )); then
  echo
  echo "Failed runs:"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi

echo
echo "All evaluations finished."