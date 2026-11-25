#!/usr/bin/env bash

# Script Summary: Submit NASA C-MAPSS distributed Spark jobs to AWS EMR.
# Purpose: Provide reproducible cloud execution for data engineering,
# validation, and machine learning workloads.
# Functionality: Validate AWS configuration, package Python modules,
# upload versioned artifacts to S3, submit EMR steps, and optionally
# monitor execution.

set -Eeuo pipefail

# ---------------------------------------------------------
# 1. Environment configuration
# ---------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

if [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.env"
    set +a
fi

AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""

# ---------------------------------------------------------
# 2. Colored terminal output
# ---------------------------------------------------------

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    GREEN=$'\033[0;32m'
    YELLOW=$'\033[0;33m'
    RED=$'\033[0;31m'
    CYAN=$'\033[0;36m'
    BOLD=$'\033[1m'
    RESET=$'\033[0m'
else
    GREEN=""
    YELLOW=""
    RED=""
    CYAN=""
    BOLD=""
    RESET=""
fi

info() {
    printf '%s[INFO]%s %s\n' "$CYAN" "$RESET" "$*"
}

warn() {
    printf '%s[WARNING]%s %s\n' "$YELLOW" "$RESET" "$*"
}

success() {
    printf '%s[SUCCESS]%s %s\n' "$GREEN" "$RESET" "$*"
}

fail() {
    printf '%s[ERROR]%s %s\n' "$RED" "$RESET" "$*" >&2
    exit 1
}

stage() {
    printf '\n%s[%s/5]%s %s\n' \
        "$BOLD$CYAN" "$1" "$RESET" "$2"
}

usage() {
    cat <<'EOF'
NASA Predictive Maintenance | AWS EMR Job Submission

Usage:
  infrastructure/aws/emr/submit_emr_job.sh --job JOB [OPTIONS]

Jobs:
  bronze              Execute Raw-to-Bronze transformation
  validate-bronze     Validate existing Bronze datasets
  validate-ml-inputs  Validate FD001 ML features, RUL labels, and splits
  train-ml            Train and evaluate FD001 Spark MLlib baselines

Options:
  --job JOB          Required Spark application
  --cluster-id ID    Override EMR_CLUSTER_ID
  --wait             Monitor the submitted step until it finishes
  --help, -h         Display this help message

Environment (.env):
  EMR_CLUSTER_ID     Existing EMR cluster identifier
  NASA_S3_BUCKET     NASA project S3 bucket
  AWS_REGION         AWS Region (default: us-east-1)

Behavior:
  - Uses existing AWS CLI credentials/profile
  - Verifies EMR cluster and Spark availability
  - Packages src/nasa_pm as a Python ZIP
  - Uploads timestamped application artifacts to S3
  - Submits a job through the AWS EMR Steps API
  - Optionally monitors execution with --wait

Does not create, terminate, or reconfigure clusters.
Does not delete existing S3 datasets.
EOF
}


# ---------------------------------------------------------
# 3. Command-line arguments
# ---------------------------------------------------------

# Purpose: Resolve the execution target.
# Functionality: Parse job options before selecting the EMR application.

CLUSTER_ID="${EMR_CLUSTER_ID:-}"
JOB_KIND=""
WAIT_FOR_COMPLETION=false

while (($#)); do
    case "$1" in
        --job)
            (($# >= 2)) || fail 'Missing value for --job'
            JOB_KIND="$2"
            shift 2
            ;;
        --cluster-id)
            (($# >= 2)) || fail 'Missing value for --cluster-id'
            CLUSTER_ID="$2"
            shift 2
            ;;
        --wait)
            WAIT_FOR_COMPLETION=true
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            fail "Unknown option: $1"
            ;;
    esac
done

# Purpose: Select the requested Spark application.
# Functionality: Map a supported job name to its entry point and EMR step.

case "$JOB_KIND" in
    bronze)
        JOB_SCRIPT="preprocess.py"
        STEP_NAME="NASA-CMAPSS-Bronze"
        ;;
    validate-bronze)
        JOB_SCRIPT="validate_bronze.py"
        STEP_NAME="NASA-CMAPSS-Bronze-Validation"
        ;;
    validate-ml-inputs)
        JOB_SCRIPT="validate_ml_inputs.py"
        STEP_NAME="NASA-CMAPSS-ML-Input-Validation"
        ;;
    train-ml)
        JOB_SCRIPT="train.py"
        STEP_NAME="NASA-CMAPSS-Spark-MLlib-Training"
        ;;
    *)
        usage
        fail "Unsupported job: $JOB_KIND"
        ;;
esac


[[ -n "$CLUSTER_ID" ]] \
    || fail 'Set EMR_CLUSTER_ID in .env or provide --cluster-id'

[[ "$CLUSTER_ID" =~ ^j-[A-Za-z0-9]+$ ]] \
    || fail 'Invalid EMR cluster ID format'

[[ -n "${NASA_S3_BUCKET:-}" ]] \
    || fail 'Set NASA_S3_BUCKET in .env'

for executable in aws python3; do
    command -v "$executable" >/dev/null 2>&1 \
        || fail "Missing executable: $executable"
done

[[ -f "$ROOT_DIR/scripts/$JOB_SCRIPT" ]] \
    || fail "Missing scripts/$JOB_SCRIPT"

[[ -d "$ROOT_DIR/src/nasa_pm" ]] \
    || fail 'Missing src/nasa_pm'

START_SECONDS=$SECONDS

printf '\n%s%sNASA Predictive Maintenance | AWS EMR%s\n' \
    "$BOLD" "$CYAN" "$RESET"

info "Selected job: $JOB_KIND"
info "AWS Region: $AWS_REGION"
info "Remote monitoring: $WAIT_FOR_COMPLETION"

# ---------------------------------------------------------
# 4. Verify cluster and Spark availability
# ---------------------------------------------------------

stage 1 "Validating AWS EMR environment"

STATE="$(aws emr describe-cluster \
    --region "$AWS_REGION" \
    --cluster-id "$CLUSTER_ID" \
    --query 'Cluster.Status.State' \
    --output text)" || fail 'Cannot describe EMR cluster'

[[ "$STATE" == WAITING || "$STATE" == RUNNING ]] \
    || fail "Cluster is not ready: $STATE"

success "Cluster state: $STATE"

SPARK_INSTALLED="$(aws emr describe-cluster \
    --region "$AWS_REGION" \
    --cluster-id "$CLUSTER_ID" \
    --query "contains(Cluster.Applications[].Name, 'Spark')" \
    --output text)" || fail 'Cannot retrieve cluster applications'

[[ "$SPARK_INSTALLED" == "True" ]] \
    || fail 'Apache Spark is not installed'

success "Apache Spark application verified"

# ---------------------------------------------------------
# 5. Package application dependencies
# ---------------------------------------------------------

stage 2 "Packaging Python application"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_PREFIX="jobs/${JOB_KIND}/${STAMP}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Purpose: Package reusable Python modules.
# Functionality: Create a Spark-compatible archive without caches.
python3 - "$ROOT_DIR/src" "$TMP_DIR/nasa_pm.zip" <<'PY'
"""Purpose: Package NASA Python modules.
Functionality: Archive importable source files for Spark execution.
"""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

source_root, output_path = (
    Path(value) for value in sys.argv[1:]
)

package = source_root / "nasa_pm"

with ZipFile(
    output_path,
    "w",
    compression=ZIP_DEFLATED,
) as archive:
    for path in sorted(package.rglob("*.py")):
        archive.write(
            path,
            path.relative_to(source_root),
        )
PY

success "Python package created"
info "Application: $JOB_SCRIPT"

# ---------------------------------------------------------
# 6. Upload versioned artifacts to S3
# ---------------------------------------------------------

stage 3 "Uploading application artifacts"

JOB_URI="s3://${NASA_S3_BUCKET}/${RUN_PREFIX}/${JOB_SCRIPT}"
PKG_URI="s3://${NASA_S3_BUCKET}/${RUN_PREFIX}/nasa_pm.zip"

info "Uploading Spark entry point"

aws s3 cp \
    "$ROOT_DIR/scripts/$JOB_SCRIPT" \
    "$JOB_URI" \
    --region "$AWS_REGION" \
    --only-show-errors \
    || fail 'Application upload failed'

success "Application uploaded"

info "Uploading Python dependencies"

aws s3 cp \
    "$TMP_DIR/nasa_pm.zip" \
    "$PKG_URI" \
    --region "$AWS_REGION" \
    --only-show-errors \
    || fail 'Dependency upload failed'

success "Dependencies uploaded"

# ---------------------------------------------------------
# 7. Build and submit EMR step
# ---------------------------------------------------------

stage 4 "Submitting remote Spark application"

# Purpose: Build an EMR job-specific step request.
# Functionality: Serialize arguments safely for AWS CLI execution.
python3 - \
    "$TMP_DIR/step.json" \
    "$JOB_URI" \
    "$PKG_URI" \
    "$NASA_S3_BUCKET" \
    "$STEP_NAME" <<'PY'
"""Purpose: Build an AWS EMR Spark step.
Functionality: Serialize the application configuration as JSON.
"""

import json
import sys
from pathlib import Path

output, job_uri, package_uri, bucket, step_name = sys.argv[1:]

step = [
    {
        "Name": step_name,
        "Type": "CUSTOM_JAR",
        "ActionOnFailure": "CONTINUE",
        "Jar": "command-runner.jar",
        "Args": [
            "spark-submit",
            "--deploy-mode",
            "client",
            "--py-files",
            package_uri,
            job_uri,
            "--bucket",
            bucket,
        ],
    }
]

Path(output).write_text(
    json.dumps(step, indent=2) + "\n",
    encoding="utf-8",
)
PY

warn 'Submitting a job may incur AWS charges.'

STEP_ID="$(aws emr add-steps \
    --region "$AWS_REGION" \
    --cluster-id "$CLUSTER_ID" \
    --steps "file://$TMP_DIR/step.json" \
    --query 'StepIds[0]' \
    --output text)" || fail 'EMR step submission failed'

[[ "$STEP_ID" == s-* ]] \
    || fail "Unexpected step ID: $STEP_ID"

success "EMR step submitted: $STEP_ID"

# ---------------------------------------------------------
# 8. Monitor execution or provide status command
# ---------------------------------------------------------

stage 5 "Remote execution status"

if [[ "$WAIT_FOR_COMPLETION" == true ]]; then
    info "Monitoring EMR step (15-second polling interval)"

    LAST_STATE=""

    while true; do
        CURRENT_STATE="$(aws emr describe-step \
            --region "$AWS_REGION" \
            --cluster-id "$CLUSTER_ID" \
            --step-id "$STEP_ID" \
            --query 'Step.Status.State' \
            --output text)" \
            || fail 'Unable to retrieve EMR step state'

        ELAPSED=$((SECONDS - START_SECONDS))

        if [[ "$CURRENT_STATE" != "$LAST_STATE" ]]; then
            info "State changed: $CURRENT_STATE"
            LAST_STATE="$CURRENT_STATE"
        fi

        case "$CURRENT_STATE" in
            COMPLETED)
                success "Spark job completed successfully"
                break
                ;;
            FAILED|CANCELLED|INTERRUPTED)
                warn "Retrieving EMR failure details"

                aws emr describe-step \
                    --region "$AWS_REGION" \
                    --cluster-id "$CLUSTER_ID" \
                    --step-id "$STEP_ID" \
                    --query 'Step.Status.FailureDetails' \
                    --output json >&2 || true

                fail "Spark job ended with state: $CURRENT_STATE"
                ;;
            PENDING|RUNNING|CANCEL_PENDING)
                printf '%s[PROGRESS]%s State: %-15s Elapsed: %ss\n' \
                    "$CYAN" "$RESET" "$CURRENT_STATE" "$ELAPSED"
                sleep 15
                ;;
            *)
                warn "Unexpected state: $CURRENT_STATE"
                sleep 15
                ;;
        esac
    done
else
    success "Step accepted by AWS EMR"
    info "Execution continues remotely"
fi

# ---------------------------------------------------------
# 9. Execution summary
# ---------------------------------------------------------

ELAPSED=$((SECONDS - START_SECONDS))

printf '\n%s%sExecution Summary%s\n' "$BOLD" "$GREEN" "$RESET"

printf 'Job:          %s\n' "$JOB_KIND"
printf 'Step ID:      %s\n' "$STEP_ID"
printf 'Region:       %s\n' "$AWS_REGION"
printf 'Elapsed:      %ss\n' "$ELAPSED"
printf 'Artifacts:    s3://%s/%s/\n' \
    "$NASA_S3_BUCKET" "$RUN_PREFIX"

if [[ "$WAIT_FOR_COMPLETION" == false ]]; then
    printf '\nMonitor the step after loading .env:\n'
    printf '  set -a; source .env; set +a\n'
    printf '  aws emr describe-step --region "$AWS_REGION" --cluster-id "$EMR_CLUSTER_ID" --step-id %q --query '\''Step.Status'\'' --output json\n' \
        "$STEP_ID"
fi

printf '\n'
