
#!/usr/bin/env bash

# Purpose: List active AWS EMR clusters.
# Functionality: Loads AWS configuration, queries AWS EMR,
# and displays color-coded cluster information and status.

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

if [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    source "$ROOT_DIR/.env"
    set +a
fi

AWS_REGION="${AWS_REGION:-us-east-1}"

# ANSI colors: enabled only when stdout is a terminal.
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

if ! command -v aws >/dev/null 2>&1; then
    printf '%sERROR: AWS CLI is not installed.%s\n' "$RED" "$RESET" >&2
    exit 1
fi

printf '\n%s%sNASA Predictive Maintenance | AWS EMR%s\n' \
    "$BOLD" "$CYAN" "$RESET"

printf '%sRegion:%s %s\n\n' \
    "$CYAN" "$RESET" "$AWS_REGION"

if ! CLUSTERS="$(aws emr list-clusters \
    --active \
    --region "$AWS_REGION" \
    --query 'Clusters[*].[Id,Name,Status.State]' \
    --output table)"; then
    printf '%sERROR: Unable to retrieve EMR clusters.%s\n' \
        "$RED" "$RESET" >&2
    exit 1
fi

if [[ -z "$CLUSTERS" ]]; then
    printf '%s[WARNING]%s No active EMR clusters found in %s.\n' \
        "$YELLOW" "$RESET" "$AWS_REGION"
else
    printf '%s[SUCCESS]%s Active EMR clusters found:\n\n' \
        "$GREEN" "$RESET"

    printf '%s\n' "$CLUSTERS"
fi

printf '\n'
