#!/usr/bin/env bash
set -euo pipefail

# Pure selection: given keep_n, a newline list of protected ami-ids, and a
# newline list of "creationDate ami-id" (any order), print ami-ids to deregister.
select_amis_to_deregister() {
  local keep_n="$1" protected_list="$2" list="$3"
  local candidates
  candidates="$(printf '%s\n' "$list" | sort -r | awk 'NF' | tail -n +"$((keep_n + 1))" | awk '{print $2}')"
  [ -n "$candidates" ] || return 0
  if [ -z "$(printf '%s\n' "$protected_list" | awk 'NF')" ]; then
    printf '%s\n' "$candidates"
    return 0
  fi
  printf '%s\n' "$candidates" | grep -Fvx -f <(printf '%s\n' "$protected_list" | awk 'NF') || true
}

main() {
  local region="${AWS_REGION:-us-east-1}"
  local keep_n="${KEEP_N:-3}"
  local lt_name="${LAUNCH_TEMPLATE_NAME:-pdfx-v2-lt}"
  local ami_prefix="${AMI_NAME_PREFIX:-pdfx-v2-docling-}"
  local protected_list="${PROTECTED_AMI_ID:-}"

  # Always protect any AMI referenced by the launch template ($Latest / $Default)
  # or any non-terminated EC2 instance. Fail closed on deletion (skip pruning) if
  # either protection query fails so we can never deregister a live AMI.
  local lt_amis_raw running_amis_raw lt_amis running_amis
  if ! lt_amis_raw="$(aws ec2 describe-launch-template-versions --region "$region" \
    --launch-template-name "$lt_name" --versions '$Latest' '$Default' \
    --query 'LaunchTemplateVersions[].LaunchTemplateData.ImageId' --output text 2>/dev/null)"; then
    echo "prune: describe-launch-template-versions failed; skipping cleanup this run."
    return 0
  fi
  if ! running_amis_raw="$(aws ec2 describe-instances --region "$region" \
    --filters 'Name=instance-state-name,Values=pending,running,stopping,stopped' \
    --query 'Reservations[].Instances[].ImageId' --output text 2>/dev/null)"; then
    echo "prune: describe-instances failed; skipping cleanup this run."
    return 0
  fi
  lt_amis="$(printf '%s\n' "$lt_amis_raw" | tr '\t' '\n')"
  running_amis="$(printf '%s\n' "$running_amis_raw" | tr '\t' '\n')"
  protected_list="$(printf '%s\n%s\n%s\n' "$protected_list" "$lt_amis" "$running_amis" | awk 'NF && $0 != "None"' | sort -u)"

  # Best-effort cleanup: a transient describe failure must not fail an already-successful deploy.
  local list
  if ! list="$(aws ec2 describe-images --region "$region" --owners self \
    --filters "Name=name,Values=${ami_prefix}*" 'Name=tag:Project,Values=pdfx' \
    --query 'Images[].[CreationDate,ImageId]' --output text 2>/dev/null)"; then
    echo "prune: describe-images failed; skipping cleanup this run."
    return 0
  fi

  local to_prune
  to_prune="$(select_amis_to_deregister "$keep_n" "$protected_list" "$list")"
  [ -n "$to_prune" ] || { echo "Nothing to prune."; return 0; }

  while read -r ami; do
    [ -n "$ami" ] || continue
    local snaps
    snaps="$(aws ec2 describe-images --region "$region" --image-ids "$ami" \
      --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text 2>/dev/null || true)"
    if [ "${DRY_RUN:-0}" = "1" ]; then
      echo "[dry-run] would deregister $ami and snapshots: $snaps"
    else
      echo "Deregistering $ami"
      aws ec2 deregister-image --region "$region" --image-id "$ami" \
        || { echo "warn: deregister $ami failed; leaving it for next run"; continue; }
      for s in $snaps; do
        [ -n "$s" ] && [ "$s" != "None" ] || continue
        aws ec2 delete-snapshot --region "$region" --snapshot-id "$s" || true
      done
    fi
  done <<< "$to_prune"
}

if [ "${BASH_SOURCE[0]}" = "${0}" ]; then main "$@"; fi
