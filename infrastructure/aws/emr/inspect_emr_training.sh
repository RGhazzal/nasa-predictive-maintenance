#!/usr/bin/env bash
# Script Summary: Inspect NASA C-MAPSS EMR training steps and S3 experiment artifacts.
# Purpose: Gather CSC 555 MLlib run evidence without changing AWS infrastructure.
# Functionality: Load local deployment configuration, inspect cluster and step states,
# list FD001 training runs, and display available JSON metrics/failure reports.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Support installation in infrastructure/aws/emr or execution from the repository root.
if [[ -f "$SCRIPT_DIR/../../../.env" ]]; then
    ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
elif [[ -f "$SCRIPT_DIR/.env" ]]; then
    ROOT_DIR="$SCRIPT_DIR"
elif [[ -f ".env" ]]; then
    ROOT_DIR="$(pwd)"
else
    printf '[ERROR] .env not found. Run from the repository root or install under infrastructure/aws/emr.\n' >&2
    exit 1
fi

# shellcheck disable=SC1091
set -a
source "$ROOT_DIR/.env"
set +a

: "${EMR_CLUSTER_ID:?Set EMR_CLUSTER_ID in .env}"
: "${NASA_S3_BUCKET:?Set NASA_S3_BUCKET in .env}"
AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""

for executable in aws python3; do
    if ! command -v "$executable" >/dev/null 2>&1; then
        printf '[ERROR] Missing executable: %s\n' "$executable" >&2
        exit 1
    fi
done

RUN_BASE="s3://${NASA_S3_BUCKET}/artifacts/models/csc555/FD001"

heading() { printf '\n=== %s ===\n' "$1"; }
warn() { printf '[WARNING] %s\n' "$*" >&2; }

# Purpose: Find and print JSON report part files from a Spark output directory.
# Functionality: List nonempty part-* objects and stream their exact S3 objects.
show_reports() {
    local run_uri="$1" report_kind="$2" listing
    local report_uri="${run_uri}/reports/${report_kind}/"
    local object_date object_time object_size key found=false

    if ! listing="$(aws s3 ls "$report_uri" --recursive --region "$AWS_REGION" 2>/dev/null)"; then
        warn "Cannot list ${report_kind} reports at ${report_uri}"
        return 0
    fi

    # Parse AWS S3 ls columns without awk regexes; Spark report files
    # are named part-* and may have different suffixes.
    while read -r object_date object_time object_size key; do
        [[ -n "${key:-}" ]] || continue
        [[ "$object_size" =~ ^[0-9]+$ ]] || continue
        (( object_size > 0 )) || continue
        [[ "${key##*/}" == part-* ]] || continue

        found=true
        printf '\n%s report: s3://%s/%s\n' "$report_kind" "$NASA_S3_BUCKET" "$key"
        if ! aws s3 cp "s3://${NASA_S3_BUCKET}/${key}" - \
            --region "$AWS_REGION" --only-show-errors; then
            warn "Could not read report: ${key}"
        fi
        printf '\n'
    done <<< "$listing"

    if [[ "$found" == false ]]; then
        printf 'No %s report part files found for this run.\n' "$report_kind"
    fi
}

heading 'EMR cluster'
if ! cluster_json="$(aws emr describe-cluster \
    --region "$AWS_REGION" \
    --cluster-id "$EMR_CLUSTER_ID" \
    --query 'Cluster.{Name:Name,State:Status.State,AutoTermination:AutoTerminationPolicy,Applications:Applications[].Name}' \
    --output json)"; then
    warn 'Unable to describe EMR cluster; continuing to S3 inspection.'
else
    printf '%s\n' "$cluster_json"
    if printf '%s' "$cluster_json" | python3 -c 'import json,sys; c=json.load(sys.stdin); sys.exit(0 if c.get("AutoTermination") is None and c.get("State") in ("RUNNING","WAITING") else 1)'; then
        warn 'Active cluster has no visible auto-termination policy. Check AWS charges and terminate after verifying results.'
    fi
fi

heading 'EMR steps (most recent first)'
if ! aws emr list-steps \
    --region "$AWS_REGION" \
    --cluster-id "$EMR_CLUSTER_ID" \
    --query 'Steps[].{ID:Id,Name:Name,State:Status.State,Failure:Status.FailureDetails.Message}' \
    --output table; then
    warn 'Unable to list EMR steps.'
fi

heading 'FD001 experiment runs'
if ! run_listing="$(aws s3 ls "${RUN_BASE}/" --region "$AWS_REGION")"; then
    warn "Unable to list experiment runs under ${RUN_BASE}/"
    exit 1
fi
printf '%s\n' "${run_listing:-No runs found.}"

# AWS S3 ls reports direct run directories as PRE lines.
if [[ -n "$run_listing" ]]; then
    while IFS= read -r run_id; do
        [[ -n "$run_id" ]] || continue
        run_uri="${RUN_BASE}/${run_id}"
        heading "Run: ${run_id}"
        show_reports "$run_uri" metrics
        show_reports "$run_uri" failure
    done < <(printf '%s\n' "$run_listing" | awk '$1 == "PRE" {gsub(/\/$/, "", $2); print $2}' | sort)
fi

heading 'Summary'
printf 'Cluster: %s\nRegion: %s\nRun prefix: %s/\n' "$EMR_CLUSTER_ID" "$AWS_REGION" "$RUN_BASE"
printf 'Read-only inspection complete. S3 directories alone do not prove successful model training.\n'
