#!/usr/bin/env bash
# Block AWS EC2 IMDS (IPv4 & IPv6) for the unprivileged pdfx-worker UID so
# untrusted PDF parsing code can never fetch IAM role credentials.
set -euo pipefail

WORKER_UID="$(id -u pdfx-worker)"

if ! iptables -C OUTPUT -m owner --uid-owner "${WORKER_UID}" -d 169.254.169.254/32 -j REJECT 2>/dev/null; then
  iptables -A OUTPUT -m owner --uid-owner "${WORKER_UID}" -d 169.254.169.254/32 -j REJECT
fi

if command -v ip6tables >/dev/null 2>&1; then
  if ! ip6tables -C OUTPUT -m owner --uid-owner "${WORKER_UID}" -d fd00:ec2::254/128 -j REJECT 2>/dev/null; then
    ip6tables -A OUTPUT -m owner --uid-owner "${WORKER_UID}" -d fd00:ec2::254/128 -j REJECT || true
  fi
fi
