"""Tests for deployment template invariants."""

import json
import os
import subprocess
from pathlib import Path

import yaml


def test_task_definition_healthcheck_uses_python_not_curl():
    template_path = Path(__file__).resolve().parents[1] / "deploy" / "task-definition.template.json"
    template = json.loads(template_path.read_text())
    health_cmd = template["containerDefinitions"][0]["healthCheck"]["command"][1]

    assert "python -c" in health_cmd
    assert "urllib.request.urlopen" in health_cmd
    assert "/api/v1/health/live" in health_cmd
    assert "curl" not in health_cmd


def test_cloudformation_healthcheck_uses_proxy_liveness():
    template_path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "pdfx-stack.yaml"
    template_text = template_path.read_text()

    assert "urlopen('http://localhost:80/api/v1/health/live', timeout=3)" in template_text
    assert "urlopen('http://localhost:80/api/v1/health', timeout=3)" not in template_text
    assert "PDFX_DEPLOY_BUILD_MODE=never" in template_text
    assert "PDFX_GPU_IMAGE=" in template_text
    assert "BackendImageRepositoryName" in template_text
    assert "agr_pdfx_backend" in template_text


def test_idle_guard_stack_has_email_alarm_path_and_schedule():
    template_path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "pdfx-idle-guard-stack.yaml"
    template_text = template_path.read_text()

    assert "AWS::Lambda::Function" in template_text
    assert "AWS::Events::Rule" in template_text
    assert "IdleRunningTooLongAlarm" in template_text
    assert "AbsoluteRunningTooLongAlarm" in template_text
    assert "IdleGuardHeartbeatMissingAlarm" in template_text
    assert "IdleGuardLambdaErrorsAlarm" in template_text
    assert "IdleGuardLambdaThrottlesAlarm" in template_text
    assert "GuardCheckSucceeded" in template_text
    assert "RUNNING_SINCE_PARAMETER_NAME" in template_text
    assert "IDLE_SINCE_PARAMETER_NAME" in template_text
    assert "ASG_STATE_PARAMETER_NAME" in template_text
    assert "ssm:GetParameter" in template_text
    assert "autoscaling:DescribeScalingActivities" in template_text
    assert "AlarmSnsTopicArn" in template_text
    assert "PDFX/IdleGuard" in template_text
    assert "Default: 130" in template_text
    assert "TreatMissingData: breaching" in template_text
    assert "TreatMissingData: notBreaching" in template_text

    deploy_script = (Path(__file__).resolve().parents[2] / "deploy" / "aws" / "deploy_idle_guard.sh").read_text()
    assert 'IDLE_ALERT_AFTER_MINUTES="130"' in deploy_script
    assert "--reuse-existing-parameters" in deploy_script
    assert "read_existing_parameter" in deploy_script
    assert "reuse_existing_parameter_unless_explicit" in deploy_script
    assert "TreatMetricsFetchFailureAsIdle" in deploy_script
    assert "LambdaArtifactBucket" in deploy_script


def test_idle_guard_reuses_stack_parameters_but_keeps_explicit_overrides(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "deploy" / "aws" / "deploy_idle_guard.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    aws_log = tmp_path / "aws.log"
    fake_aws = fake_bin / "aws"
    fake_aws.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_AWS_LOG"
case "$*" in
  *BackendAsgName*) echo stored-asg ;;
  *ProxyMetricsUrl*) echo https://stored.example/api/v1/metrics ;;
  *IdleAlertAfterMinutes*) echo 131 ;;
  *AbsoluteAlertAfterMinutes*) echo 1500 ;;
  *ScheduleExpression*) echo 'rate(10 minutes)' ;;
  *MetricsTimeoutSeconds*) echo 9 ;;
  *TreatMetricsFetchFailureAsIdle*) echo false ;;
  *AlarmSnsTopicArn*) echo arn:aws:sns:us-east-1:123456789012:stored-topic ;;
  *LambdaArtifactBucket*) echo stored-bucket ;;
esac
"""
    )
    fake_aws.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["FAKE_AWS_LOG"] = str(aws_log)

    result = subprocess.run(
        [
            str(script_path),
            "--reuse-existing-parameters",
            "--idle-alert-after-minutes",
            "999",
        ],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    calls = aws_log.read_text()
    deploy_call = next(line for line in calls.splitlines() if "cloudformation deploy" in line)
    assert "BackendAsgName=stored-asg" in deploy_call
    assert "ProxyMetricsUrl=https://stored.example/api/v1/metrics" in deploy_call
    assert "IdleAlertAfterMinutes=999" in deploy_call
    assert "AbsoluteAlertAfterMinutes=1500" in deploy_call
    assert "ScheduleExpression=rate(10 minutes)" in deploy_call
    assert "MetricsTimeoutSeconds=9" in deploy_call
    assert "TreatMetricsFetchFailureAsIdle=false" in deploy_call
    assert "AlarmSnsTopicArn=arn:aws:sns:us-east-1:123456789012:stored-topic" in deploy_call
    assert "LambdaArtifactBucket=stored-bucket" in deploy_call
    assert "--tags Team=specialists Project=pdfx" in deploy_call


def test_deploy_script_supports_explicit_image_tag():
    script_path = Path(__file__).resolve().parents[1] / "deploy" / "deploy.sh"
    script = script_path.read_text()

    assert "--image-tag" in script
    assert 'IMAGE_TAG="latest"' in script
    assert "agr_pdfx_proxy:${IMAGE_TAG}" in script


def test_proxy_idle_timeout_defaults_to_two_hours():
    config_path = Path(__file__).resolve().parents[1] / "app" / "config.py"
    config_text = config_path.read_text()
    stack_path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "pdfx-stack.yaml"
    stack_text = stack_path.read_text()

    assert 'IDLE_TIMEOUT_MINUTES", "120"' in config_text
    assert "IdleTimeoutMinutes:" in stack_text
    assert 'Default: "120"' in stack_text


def test_review_operational_limits_are_in_proxy_task_templates():
    task_template = json.loads(
        (Path(__file__).resolve().parents[1] / "deploy" / "task-definition.template.json").read_text()
    )
    environment = {
        item["name"]: item["value"]
        for item in task_template["containerDefinitions"][0]["environment"]
    }
    stack_text = (
        Path(__file__).resolve().parents[2] / "deploy" / "aws" / "pdfx-stack.yaml"
    ).read_text()

    assert environment["REPLAY_RETRY_DELAY_SECONDS"] == "30"
    assert environment["REPLAY_MAX_QUEUE_AGE_SECONDS"] == "86400"
    assert environment["SHARED_RUNNING_MAX_AGE_MINUTES"] == "60"
    assert "Name: REPLAY_RETRY_DELAY_SECONDS" in stack_text
    assert "Name: REPLAY_MAX_QUEUE_AGE_SECONDS" in stack_text
    assert "Name: SHARED_RUNNING_MAX_AGE_MINUTES" in stack_text


def test_backend_deploy_supports_prebuilt_gpu_image():
    script_path = Path(__file__).resolve().parents[2] / "deploy" / "deploy.sh"
    script = script_path.read_text()
    compose_path = Path(__file__).resolve().parents[2] / "deploy" / "docker-compose.gpu.yml"
    compose_text = compose_path.read_text()
    prebuilt_compose_path = Path(__file__).resolve().parents[2] / "deploy" / "docker-compose.gpu.prebuilt.yml"
    prebuilt_compose_text = prebuilt_compose_path.read_text()

    assert "PDFX_DEPLOY_BUILD_MODE" in script
    assert "PDFX_DEPLOY_PULL_IMAGES" in script
    assert "SHOULD_PULL_PREBUILT_GPU_IMAGE" in script
    assert 'docker-compose.gpu.prebuilt.yml" -p "$PROJECT_NAME"' in script
    assert '[ "${PDFX_DEPLOY_PULL_IMAGES}" = "always" ]' in script
    assert '[ "${PDFX_DEPLOY_PULL_IMAGES}" = "auto" ] && [ "${PDFX_DEPLOY_BUILD_MODE}" = "never" ]' in script
    assert "docker compose \"${COMPOSE_ARGS[@]}\" pull app worker" in script
    assert "Waiting for NVIDIA container runtime" in script
    assert "PDFX_NVIDIA_PROBE_TIMEOUT_SECONDS" in script
    assert "docker run --rm --gpus all --entrypoint nvidia-smi" in script
    assert "PDFX_WORKER_CUDA_PROBE_TIMEOUT_SECONDS" in script
    assert "GPU worker CUDA" in script
    assert "PDFX_FLASK_HEALTH_TIMEOUT_SECONDS" in script
    assert "wait_for_flask_health" in script
    assert "torch.cuda.mem_get_info(0)" in script
    assert "PDFX_PREWARM_MODELS" in script
    assert "Prewarming Marker models into persistent cache" in script
    assert "from marker.models import create_model_dict" in script
    assert "marker_worker_ready.json" in script
    assert "PDFX_GPU_IMAGE" in compose_text
    assert "image: ${PDFX_GPU_IMAGE:-pdfx-gpu}" in compose_text
    assert "PDFX_MARKER_READY_FILE" in compose_text
    assert "PDFX_HEALTH_REQUIRE_MARKER_READY" in compose_text
    assert "PDFX_WORKER_PRELOAD_MARKER_MODELS" in compose_text
    assert "../app:/app/app:ro" not in compose_text
    assert "../celery_app.py:/app/celery_app.py:ro" not in compose_text
    assert "../config.py:/app/config.py:ro" not in compose_text
    assert "../app:/app/app:ro" not in prebuilt_compose_text
    assert "../celery_app.py:/app/celery_app.py:ro" not in prebuilt_compose_text
    assert "../config.py:/app/config.py:ro" not in prebuilt_compose_text


def test_deploy_script_supports_environment_scoped_resources():
    script_path = Path(__file__).resolve().parents[1] / "deploy" / "deploy.sh"
    script = script_path.read_text()

    assert "--ssm-prefix" in script
    assert 'SSM_PREFIX="/pdfx"' in script
    assert 'TASK_FAMILY="${TASK_FAMILY:-$SERVICE_NAME}"' in script
    assert 'LOG_GROUP="${LOG_GROUP:-/ecs/$SERVICE_NAME}"' in script
    assert 'QUEUE_PREFIX="${QUEUE_PREFIX:-${SERVICE_NAME}-queue}"' in script
    assert 'AWS_CMD=(aws --region "$REGION")' in script
    assert 'AWS_CMD=(aws --profile "$PROFILE" --region "$REGION")' in script
    assert '"${AWS_CMD[@]}" ssm get-parameter' in script
    assert "read_optional_param()" in script
    assert 'ensure_ssm_param "${SSM_PREFIX}/asg-startup-replacement-attempts" "1"' in script
    assert 'require_ssm_param "${SSM_PREFIX}/database-url"' in script
    assert 'if $DRY_RUN; then' in script
    assert "Would create placeholder SSM parameter" in script
    assert '"minimumHealthyPercent":100' in script
    assert '"maximumPercent":200' in script
    assert '--deployment-configuration "$DEPLOYMENT_CONFIGURATION"' in script
    assert 'ACTIVE_TASK_DEF=$("${AWS_CMD[@]}" ecs describe-services' in script
    assert 'PRIMARY_ROLLOUT_STATE=$("${AWS_CMD[@]}" ecs describe-services' in script
    assert '"$ACTIVE_TASK_DEF" != "$TASK_DEF_ARN"' in script
    assert 'case "$PRIMARY_ROLLOUT_STATE" in' in script
    assert "ECS_ROLLOUT_VERIFY_ATTEMPTS" in script
    assert "ECS_ROLLOUT_VERIFY_DELAY_SECONDS" in script


def test_deploy_script_fails_when_ecs_stabilizes_after_rollback(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "proxy" / "deploy" / "deploy.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_aws = fake_bin / "aws"
    fake_aws.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
args="$*"
case "$args" in
  *"ssm get-parameter"*"/aws-account-id"*) echo 123456789012 ;;
  *"ssm get-parameter"*"/ec2-instance-id"*) echo i-0123456789abcdef0 ;;
  *"ssm get-parameter"*"/execution-role-name"*) echo execution-role ;;
  *"ssm get-parameter"*"/task-role-name"*) echo task-role ;;
  *"ssm get-parameter"*"/audit-s3-bucket"*) echo audit-bucket ;;
  *"ssm get-parameter"*"/backend-asg-name"*) echo pdfx-backend ;;
  *"ssm get-parameter"*"/sentry-"*) echo disabled ;;
  *"ssm get-parameter"*) echo configured ;;
  *"ecs register-task-definition"*) echo arn:aws:ecs:us-east-1:123456789012:task-definition/pdfx-proxy:52 ;;
  *"ecs update-service"*) echo '{}' ;;
  *"ecs wait services-stable"*) exit 0 ;;
  *"ecs describe-services"*"taskDefinition"*) echo arn:aws:ecs:us-east-1:123456789012:task-definition/pdfx-proxy:51 ;;
  *"ecs describe-services"*"rolloutState"*) echo COMPLETED ;;
  *) echo "unexpected aws invocation: $args" >&2; exit 90 ;;
esac
"""
    )
    fake_aws.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"

    result = subprocess.run(
        [str(script_path), "--image-tag", "new-release"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert "ECS stabilized on a different task definition" in result.stderr
    assert "pdfx-proxy:52" in result.stderr
    assert "pdfx-proxy:51" in result.stderr


def test_deploy_script_waits_for_rollout_state_to_catch_up(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "proxy" / "deploy" / "deploy.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rollout_state_file = tmp_path / "rollout-state-count"
    fake_aws = fake_bin / "aws"
    fake_aws.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
args="$*"
case "$args" in
  *"ssm get-parameter"*"/aws-account-id"*) echo 123456789012 ;;
  *"ssm get-parameter"*"/ec2-instance-id"*) echo i-0123456789abcdef0 ;;
  *"ssm get-parameter"*"/execution-role-name"*) echo execution-role ;;
  *"ssm get-parameter"*"/task-role-name"*) echo task-role ;;
  *"ssm get-parameter"*"/audit-s3-bucket"*) echo audit-bucket ;;
  *"ssm get-parameter"*"/backend-asg-name"*) echo pdfx-backend ;;
  *"ssm get-parameter"*"/sentry-"*) echo disabled ;;
  *"ssm get-parameter"*) echo configured ;;
  *"ecs register-task-definition"*) echo arn:aws:ecs:us-east-1:123456789012:task-definition/pdfx-proxy:52 ;;
  *"ecs update-service"*) echo '{}' ;;
  *"ecs wait services-stable"*) exit 0 ;;
  *"ecs describe-services"*"taskDefinition"*) echo arn:aws:ecs:us-east-1:123456789012:task-definition/pdfx-proxy:52 ;;
  *"ecs describe-services"*"rolloutState"*)
    count=$(cat "$FAKE_ROLLOUT_STATE_FILE" 2>/dev/null || echo 0)
    count=$((count + 1))
    printf '%s\n' "$count" > "$FAKE_ROLLOUT_STATE_FILE"
    if ((count == 1)); then echo IN_PROGRESS; else echo COMPLETED; fi
    ;;
  *) echo "unexpected aws invocation: $args" >&2; exit 90 ;;
esac
"""
    )
    fake_aws.chmod(0o755)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "FAKE_ROLLOUT_STATE_FILE": str(rollout_state_file),
            "ECS_ROLLOUT_VERIFY_ATTEMPTS": "3",
            "ECS_ROLLOUT_VERIFY_DELAY_SECONDS": "0",
        }
    )

    result = subprocess.run(
        [str(script_path), "--image-tag", "new-release"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Rollout state is still IN_PROGRESS" in result.stdout
    assert "Service is stable on" in result.stdout
    assert rollout_state_file.read_text().strip() == "2"


def test_v2_stack_ami_update_preserves_other_parameters_and_handles_noop(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    workflow_path = repo_root / ".github" / "workflows" / "main-build-and-deploy.yml"
    workflow = yaml.safe_load(workflow_path.read_text())
    update_script = next(
        step["run"]
        for step in workflow["jobs"]["deploy-prod"]["steps"]
        if step.get("name") == "Update PDFX v2 stack AmiId"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    aws_log = tmp_path / "aws.log"
    fake_aws = fake_bin / "aws"
    fake_aws.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_AWS_LOG"
case "$*" in
  *"cloudformation describe-stacks"*)
    echo '{"Stacks":[{"Parameters":[{"ParameterKey":"AmiId","ParameterValue":"ami-old"},{"ParameterKey":"AlertTopicArn","ParameterValue":"arn:aws:sns:us-east-1:123:topic"}]}]}'
    ;;
  *"cloudformation update-stack"*)
    if [ "${FAKE_NOOP:-0}" = "1" ]; then
      echo "An error occurred (ValidationError): No updates are to be performed." >&2
      exit 254
    fi
    echo '{"StackId":"arn:aws:cloudformation:us-east-1:123:stack/pdfx-v2-staging/1"}'
    ;;
  *"cloudformation wait stack-update-complete"*)
    exit 0
    ;;
  *)
    echo "unexpected aws invocation: $*" >&2
    exit 90
    ;;
esac
"""
    )
    fake_aws.chmod(0o755)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "FAKE_AWS_LOG": str(aws_log),
            "AWS_REGION": "us-east-1",
            "CFN_STACK_NAME": "pdfx-v2-staging",
            "NEW_AMI_ID": "ami-00000000000000002",
        }
    )

    result = subprocess.run(
        ["bash", "-c", update_script],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    calls = aws_log.read_text()
    assert "--use-previous-template" in calls
    assert "--capabilities CAPABILITY_NAMED_IAM" in calls
    assert '"ParameterKey": "AmiId", "ParameterValue": "ami-00000000000000002"' in calls
    assert '"ParameterKey": "AlertTopicArn", "UsePreviousValue": true' in calls

    env["FAKE_NOOP"] = "1"
    noop_result = subprocess.run(
        ["bash", "-c", update_script],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert noop_result.returncode == 0, noop_result.stderr
    assert "Stack already references target AMI" in noop_result.stdout


def test_task_definition_is_environment_parameterized():
    template_path = Path(__file__).resolve().parents[1] / "deploy" / "task-definition.template.json"
    template_text = template_path.read_text()
    template = json.loads(template_text)

    assert template["family"] == "${TASK_FAMILY}"
    assert int(template["memory"]) >= 2048
    assert template["ephemeralStorage"] == {"sizeInGiB": 50}
    container = template["containerDefinitions"][0]
    assert container["name"] == "${CONTAINER_NAME}"
    assert {"name": "QUEUE_S3_PREFIX", "value": "${QUEUE_S3_PREFIX}"} in container["environment"]
    assert {"name": "QUEUE_S3_REGION", "value": "${QUEUE_S3_REGION}"} in container["environment"]
    assert {"name": "QUEUE_CLAIM_TTL_SECONDS", "value": "900"} in container["environment"]
    assert {"name": "REPLAY_MAX_QUEUE_AGE_SECONDS", "value": "86400"} in container["environment"]
    assert {"name": "ACCEPTED_STATUS_RETENTION_SECONDS", "value": "604800"} in container["environment"]
    assert {"name": "ACCEPTED_CLEANUP_BATCH_SIZE", "value": "25"} in container["environment"]
    assert {"name": "STATUS_DB_TIMEOUT_SECONDS", "value": "5"} in container["environment"]
    assert {"name": "STATUS_ERROR_MESSAGE_MAX_CHARS", "value": "4000"} in container["environment"]
    assert {"name": "PROXY_SHUTDOWN_GRACE_SECONDS", "value": "90"} in container["environment"]
    assert {"name": "MAX_UPLOAD_BYTES", "value": "524288000"} in container["environment"]
    assert {"name": "MAX_MULTIPART_OVERHEAD_BYTES", "value": "10485760"} in container["environment"]
    assert container["secrets"][0]["valueFrom"].startswith("${SSM_PREFIX}/")
    assert {"name": "BACKEND_ASG_NAME", "valueFrom": "${SSM_PREFIX}/backend-asg-name"} in container["secrets"]
    assert {
        "name": "ASG_STARTUP_REPLACEMENT_ATTEMPTS",
        "valueFrom": "${SSM_PREFIX}/asg-startup-replacement-attempts",
    } in container["secrets"]
    assert {"name": "STATUS_DATABASE_URL", "valueFrom": "${SSM_PREFIX}/database-url"} in container["secrets"]
    assert container["stopTimeout"] == 120
    assert container["logConfiguration"]["options"]["awslogs-group"] == "${LOG_GROUP}"


def test_iam_policy_is_environment_parameterized_and_allows_image_tags():
    template_path = Path(__file__).resolve().parents[1] / "deploy" / "iam-policy.template.json"
    template_text = template_path.read_text()
    template = json.loads(template_text)

    assert "parameter/${SSM_PARAMETER_RESOURCE}/*" in template_text
    assert "autoscaling:SetDesiredCapacity" in template_text
    assert "autoscaling:SetInstanceHealth" in template_text
    assert "autoscaling:DescribeAutoScalingGroups" in template_text
    assert "instance/${EC2_INSTANCE_RESOURCE}" in template_text
    assert "autoScalingGroupName/${BACKEND_ASG_RESOURCE}" in template_text

    object_statement = next(
        statement
        for statement in template["Statement"]
        if statement["Sid"] == "S3QueueReadWriteObjects"
    )
    assert "s3:PutObjectTagging" in object_statement["Action"]

    gh_policy_path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "github-actions-deploy-policy.json"
    gh_policy_text = gh_policy_path.read_text()
    gh_policy = json.loads(gh_policy_text)
    assert "repository/agr_pdfx_proxy" not in gh_policy_text
    assert "repository/agr_pdfx_backend" not in gh_policy_text
    assert "stack/pdfx-v2-staging/*" in gh_policy_text
    assert "autoScalingGroupName/pdfx-v2-asg" in gh_policy_text
    v2_role_pass = next(
        statement
        for statement in gh_policy["Statement"]
        if statement["Sid"] == "PassV2HostRoleToEc2"
    )
    assert v2_role_pass["Action"] == "iam:PassRole"
    assert v2_role_pass["Resource"] == (
        "arn:aws:iam::100225593120:role/pdfx-v2-host-role"
    )

    stack_path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "pdfx-stack.yaml"
    stack_text = stack_path.read_text()
    assert "ecr:GetAuthorizationToken" in stack_text
    assert "ecr:GetDownloadUrlForLayer" in stack_text
    assert "repository/${BackendImageRepositoryName}" in stack_text
    assert "QueueRetentionDays" in stack_text
    assert "pdfx-expire-proxy-queue-jobs" in stack_text
    assert "pdfx-expire-proxy-queue-payloads" in stack_text
    assert "pdfx-expire-proxy-queue-claims" in stack_text
    assert "ProxyTaskEphemeralStorageGiB" in stack_text
    assert "EphemeralStorage:" in stack_text


def test_sentry_task_configuration_preserves_kill_switch_and_requires_explicit_project():
    import importlib.util
    import pytest
    path = Path(__file__).resolve().parents[1] / 'deploy' / 'sentry_task_config.py'
    spec = importlib.util.spec_from_file_location('sentry_task_config', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    task = {'containerDefinitions': [{'environment': [{'name': 'SENTRY_ENABLED', 'value': 'false'}]}]}
    with pytest.raises(ValueError):
        module.configure(task, 'runtime-secret', '', 'production', 'sha')
    result = module.configure(task, 'runtime-secret', 'pdfx-prod', 'production', 'sha')
    values = {v['name']: v['value'] for v in result['containerDefinitions'][0]['environment']}
    assert values['SENTRY_ENABLED'] == 'false'
    assert values['SENTRY_RELEASE'] == 'pdfx@sha'
    assert values['SENTRY_PROJECT'] == 'pdfx-prod'
    assert 'SENTRY_DSN' not in values


def test_durable_artifacts_storage_is_wired_in_both_deploy_paths():
    root = Path(__file__).resolve().parents[2]
    task = json.loads((root / "proxy/deploy/task-definition.template.json").read_text())
    env = {item["name"]: item["value"] for item in task["containerDefinitions"][0]["environment"]}
    assert env["ARTIFACT_S3_BUCKET"] == "${QUEUE_S3_BUCKET}"
    assert env["ARTIFACT_S3_PREFIX"] == "${ARTIFACT_S3_PREFIX}"
    deploy = (root / "proxy/deploy/deploy.sh").read_text()
    assert 'ARTIFACT_S3_PREFIX=${ARTIFACT_S3_PREFIX:-pdfx/audit}' in deploy
    cfn = (root / "deploy/aws/pdfx-stack.yaml").read_text()
    assert 'Name: ARTIFACT_S3_BUCKET\n              Value: !Ref AuditBucket' in cfn
    assert 'Name: ARTIFACT_S3_PREFIX\n              Value: !Ref AuditPrefix' in cfn
