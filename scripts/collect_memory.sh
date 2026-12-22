#!/bin/bash

set -euo pipefail

JOBS=$(awk -F, 'NR > 1 {print $1}' times.csv \
    | sort -u | paste -sd, -)

TEMP=$(mktemp)
trap 'rm -f "$TEMP"' EXIT

sacct -j "$JOBS" \
    --units=K \
    --noheader \
    --parsable2 \
    --format=JobIDRaw,State,ExitCode,MaxRSS,AveRSS \
    > "$TEMP"

{
    echo "job,step,maxrss,averss"

    awk -F'|' '
    $1 ~ /^[0-9]+\.[0-9]+$/ &&
    $2 == "COMPLETED" &&
    $3 == "0:0" {
        split($1, id, /\./)
        print id[1] "," id[2] "," $4 "," $5
    }' "$TEMP"

} > memory.csv

echo "Memory measurements collected."
