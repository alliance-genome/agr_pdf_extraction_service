#!/usr/bin/env bash
# Fetch least-privilege PDFX v2 runtime configuration from AWS SSM Parameter Store
# into a mode-0600 root-owned /run/pdfx-api/env file readable only by pdfx-api.
# Intentionally does NOT read /pdfx/backend-env or /pdfx/database-url-migrate.
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
SHARED_PREFIX="${PDFX_SHARED_SSM_PREFIX:-/pdfx}"
V2_PREFIX="${PDFX_V2_SSM_PREFIX:-/pdfx-v2}"
OUT_DIR="/run/pdfx-api"
OUT_FILE="${OUT_DIR}/env"

mkdir -p "${OUT_DIR}"
umask 0077

get_ssm() {
  local name="$1"
  local decrypt="${2:-false}"
  local required="${3:-false}"
  local args=(ssm get-parameter --region "${REGION}" --name "${name}" --query "Parameter.Value" --output text)
  if [[ "${decrypt}" == "true" ]]; then
    args+=(--with-decryption)
  fi
  local val=""
  if val="$(aws "${args[@]}" 2>/dev/null)"; then
    printf '%s' "${val}"
  elif [[ "${required}" == "true" ]]; then
    echo "ERROR: Required SSM parameter ${name} could not be read" >&2
    exit 1
  fi
}

INSTANCE_ID="$(
  TOKEN="$(curl -fsS -X PUT 'http://169.254.169.254/latest/api/token' -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' 2>/dev/null || true)"
  if [[ -n "${TOKEN}" ]]; then
    curl -fsS -H "X-aws-ec2-metadata-token: ${TOKEN}" 'http://169.254.169.254/latest/meta-data/instance-id' 2>/dev/null || hostname
  else
    hostname
  fi
)"

DATABASE_URL="$(get_ssm "${SHARED_PREFIX}/database-url" true true)"
AUDIT_S3_BUCKET="$(get_ssm "${SHARED_PREFIX}/audit-s3-bucket" false true)"
COGNITO_USER_POOL_ID="$(get_ssm "${SHARED_PREFIX}/cognito-user-pool-id" false true)"
COGNITO_REGION="$(get_ssm "${SHARED_PREFIX}/cognito-region" false false)"
COGNITO_REQUIRED_SCOPE="$(get_ssm "${SHARED_PREFIX}/cognito-required-scope" false false)"
COGNITO_ACCEPTED_SCOPES="$(get_ssm "${SHARED_PREFIX}/cognito-accepted-scopes" false false)"
COGNITO_ACCEPTED_CLIENT_IDS="$(get_ssm "${SHARED_PREFIX}/cognito-accepted-client-ids" false false)"
SENTRY_RUNTIME_SECRET_ID="$(get_ssm "${V2_PREFIX}/sentry-runtime-secret-id" false false)"
SENTRY_PROJECT="$(get_ssm "${V2_PREFIX}/sentry-project" false false)"
SENTRY_ENVIRONMENT="$(get_ssm "${V2_PREFIX}/sentry-environment" false false)"
SENTRY_ALLOW_INSECURE_DSN="$(get_ssm "${V2_PREFIX}/sentry-allow-insecure-dsn" false false)"

RELEASE_SHA="$(cat /opt/pdfx/release 2>/dev/null || echo v2)"

TMP_FILE="${OUT_FILE}.tmp.$$"
cat > "${TMP_FILE}" <<EOF
AWS_REGION=${REGION}
PDFX_INSTANCE_ID=${INSTANCE_ID}
PDFX_BIND_ADDR=0.0.0.0:8080
DATABASE_URL=${DATABASE_URL}
RDS_CA_BUNDLE_PATH=/opt/pdfx/rds-ca.pem
AUDIT_S3_BUCKET=${AUDIT_S3_BUCKET}
ARTIFACT_S3_PREFIX=pdfx/audit
QUEUE_S3_PREFIX=pdfx-proxy-queue/payloads/v2
COGNITO_REGION=${COGNITO_REGION:-${REGION}}
COGNITO_USER_POOL_ID=${COGNITO_USER_POOL_ID}
COGNITO_REQUIRED_SCOPE=${COGNITO_REQUIRED_SCOPE}
COGNITO_ACCEPTED_SCOPES=${COGNITO_ACCEPTED_SCOPES}
COGNITO_ACCEPTED_CLIENT_IDS=${COGNITO_ACCEPTED_CLIENT_IDS}
SCRATCH_DIR=/var/lib/pdfx/scratch
WORKER_BASE_URL=http://127.0.0.1:8081
WORKER_BASE_URLS=http://127.0.0.1:8081,http://127.0.0.1:8082,http://127.0.0.1:8083
WORKER_RESTART_COMMANDS=sudo -n /bin/systemctl restart pdfx-worker@8081.service;sudo -n /bin/systemctl restart pdfx-worker@8082.service;sudo -n /bin/systemctl restart pdfx-worker@8083.service
JOB_TIMEOUT_SECONDS=2100
IMAGE_URL_TTL_SECONDS=3600
STATUS_ERROR_MESSAGE_MAX_CHARS=4000
SENTRY_RUNTIME_SECRET_ID=${SENTRY_RUNTIME_SECRET_ID}
SENTRY_PROJECT=${SENTRY_PROJECT:-pdfx-prod}
SENTRY_ENVIRONMENT=${SENTRY_ENVIRONMENT:-prod}
SENTRY_RELEASE=pdfx@${RELEASE_SHA}
SENTRY_ALLOW_INSECURE_DSN=${SENTRY_ALLOW_INSECURE_DSN:-true}
EOF

chown pdfx-api:pdfx "${TMP_FILE}"
chmod 0600 "${TMP_FILE}"
mv -f "${TMP_FILE}" "${OUT_FILE}"
