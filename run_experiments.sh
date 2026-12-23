#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
    echo "Usage: $0 EXPERIMENT_NAME [EXPERIMENT_NAME ...]" >&2
    exit 1
fi

for name in "$@"; do
    grid-search --sender_id 1 --model contextual_bandit --version "$name" \
        --n_jobs 3 --n_samples 128
    test-any-model --sender_id 1 --model contextual_bandit --experiment_version "$name" \
        --n_jobs 2 --repetitions 10
done
