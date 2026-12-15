"""Tests for the PDFX v2 main branch deployment workflow."""

from pathlib import Path
import re
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "main-build-and-deploy.yml"
PACKER_TEMPLATE_PATH = ROOT / "deploy" / "aws" / "v2" / "ami" / "pdfx-v2.pkr.hcl"
PRUNE_SCRIPT_PATH = ROOT / "deploy" / "aws" / "v2" / "ami" / "prune_v2_amis.sh"


def _load_workflow():
    return yaml.safe_load(WORKFLOW_PATH.read_text())


def _v2_runtime_path_pattern():
    detector = next(
        step
        for step in _load_workflow()["jobs"]["on-merge"]["steps"]
        if step.get("id") == "changed"
    )["run"]
    match = re.search(
        r"if grep -Eq '([^']*pdfx-v2\\\.pkr\\\.hcl[^']*)' <<< \"\$changed_files\"; then",
        detector,
    )
    assert match is not None
    return re.compile(match.group(1))


def test_workflow_supports_merged_prs_and_manual_recovery():
    workflow = WORKFLOW_PATH.read_text()

    assert "pull_request:" in workflow
    assert "types: [closed]" in workflow
    assert "github.event.pull_request.merged == true" in workflow
    assert "workflow_dispatch:" in workflow
    assert "force_deploy:" in workflow
    assert "bake_only:" in workflow
    assert "build_subnet_id:" in workflow
    assert "default: subnet-3ebf4477" in workflow
    assert "no-deploy" in workflow
    # Ensure retired v1 proxy/ECR/ECS/idle-guard paths are completely gone.
    assert "agr_pdfx_proxy" not in workflow
    assert "agr_pdfx_backend" not in workflow
    assert "pdfx-ec2-profile" not in workflow
    assert "pdfx-idle-guard" not in workflow


def test_packer_v2_template_writes_manifest_and_polls_long_enough():
    template = PACKER_TEMPLATE_PATH.read_text()

    polling = re.search(r"aws_polling\s*\{(?P<body>.*?)\}", template, re.DOTALL)
    assert polling is not None
    assert re.search(r"delay_seconds\s*=\s*30\b", polling.group("body"))
    assert re.search(r"max_attempts\s*=\s*180\b", polling.group("body"))

    manifest = re.search(r'post-processor\s+"manifest"\s*\{(?P<body>.*?)\}', template, re.DOTALL)
    assert manifest is not None
    assert 'output     = "manifest.json"' in manifest.group("body")


def test_workflow_uses_one_environment_scoped_oidc_release_job():
    data = _load_workflow()
    jobs = data["jobs"]

    environments = {
        name: job["environment"]
        for name, job in jobs.items()
        if "environment" in job
    }
    assert environments == {"deploy-prod": "prod"}

    id_token_writers = {
        name
        for name, job in jobs.items()
        if (job.get("permissions") or {}).get("id-token") == "write"
    }
    assert id_token_writers == {"deploy-prod"}

    step_uses = [
        step.get("uses", "")
        for job in jobs.values()
        for step in (job.get("steps") or [])
    ]
    assert step_uses.count("aws-actions/configure-aws-credentials@v5") == 1
    assert "hashicorp/setup-packer@v3" in step_uses
    assert "aws-actions/amazon-ecr-login@v2" not in step_uses

    workflow_text = WORKFLOW_PATH.read_text()
    assert "role-to-assume: ${{ secrets.GH_ACTIONS_AWS_ROLE }}" in workflow_text
    assert "role-duration-seconds: 10800" in workflow_text
    assert "CFN_STACK_NAME: pdfx-v2-staging" in workflow_text
    assert "ASG_NAME: pdfx-v2-asg" in workflow_text
    assert "BUILD_SUBNET_ID: ${{ inputs.build_subnet_id || 'subnet-3ebf4477' }}" in workflow_text


def test_v2_runtime_change_scope_matches_packer_inputs():
    pattern = _v2_runtime_path_pattern()

    triggering_paths = (
        "pdfx-rs/Cargo.toml",
        "pdfx-rs/Cargo.lock",
        "pdfx-rs/rust-toolchain.toml",
        "pdfx-rs/crates/pdfx-pdf/src/lib.rs",
        "worker-v2/engine.py",
        "pdfx_observability.py",
        "app/services/abc_markdown_policy.py",
        "app/services/page_provenance.py",
        "deploy/aws/v2/ami/pdfx-v2.pkr.hcl",
        "deploy/aws/v2/ami/provision_v2.sh",
        "deploy/aws/v2/scripts/load_ssm_env.sh",
        "deploy/aws/v2/systemd/pdfx-api.service",
        "deploy/aws/ami/test-sample.pdf",
        "deploy/aws/ami/test-scan.pdf",
    )
    ignored_paths = (
        "README.md",
        "deploy/aws/v2/pdfx-v2-stack.yaml",
        "deploy/aws/v2/ami/prune_v2_amis.sh",
        "tests/test_something.py",
        ".github/workflows/main-build-and-deploy.yml",
    )

    assert all(pattern.search(path) for path in triggering_paths)
    assert not any(pattern.search(path) for path in ignored_paths)


def test_rollout_order_enforces_zero_downtime_and_post_rollout_pruning():
    steps = _load_workflow()["jobs"]["deploy-prod"]["steps"]
    step_names = [step.get("name", "") for step in steps]

    bake_idx = step_names.index("Bake PDFX v2 GPU AMI")
    stack_idx = step_names.index("Update PDFX v2 stack AmiId")
    refresh_idx = step_names.index("Roll PDFX v2 ASG with zero-downtime instance refresh")
    smoke_idx = step_names.index("Smoke test public PDFX v2 health endpoint")
    prune_idx = step_names.index("Prune old PDFX v2 baked AMIs")

    assert bake_idx < stack_idx < refresh_idx < smoke_idx < prune_idx
    assert "aws ec2 wait image-available" in steps[bake_idx]["run"]
    assert '"MinHealthyPercentage":100' in steps[refresh_idx]["run"]
    assert '"MaxHealthyPercentage":200' in steps[refresh_idx]["run"]
    assert '"InstanceWarmup":600' in steps[refresh_idx]["run"]
    assert '"AutoRollback":false' in steps[refresh_idx]["run"]
    assert "cancel-instance-refresh" in steps[refresh_idx]["run"]
    assert "/api/v1/health" in steps[smoke_idx]["run"]
    assert "prune_v2_amis.sh" in steps[prune_idx]["run"]


def test_prune_v2_amis_selection_keeps_latest_and_protected():
    sample = "\n".join(
        [
            "2026-12-08T01:00:00Z ami-1",
            "2026-12-10T03:00:00Z ami-5",
            "2026-12-09T01:00:00Z ami-2",
            "2026-12-10T01:00:00Z ami-3",
            "2026-12-10T02:00:00Z ami-4",
        ]
    )
    out = subprocess.check_output(
        [
            "bash",
            "-c",
            f'source "{PRUNE_SCRIPT_PATH}" && select_amis_to_deregister 3 "$1" "$2"',
            "_",
            "ami-1\nami-5",
            sample,
        ],
        text=True,
    )
    # Newest 3 are ami-5, ami-4, ami-3; ami-1 is protected -> only ami-2 pruned.
    assert out.strip().splitlines() == ["ami-2"]


def test_prune_v2_amis_skips_deletion_when_protection_query_fails(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    aws_log = tmp_path / "aws.log"
    fake_aws = fake_bin / "aws"
    fake_aws.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_AWS_LOG"
case "$*" in
  *"describe-launch-template-versions"*)
    [ "${FAIL_LT:-0}" = "1" ] && exit 1
    echo "ami-1"
    ;;
  *"describe-instances"*)
    [ "${FAIL_INST:-0}" = "1" ] && exit 1
    echo "ami-1"
    ;;
  *)
    echo "unexpected aws call: $*" >&2
    exit 90
    ;;
esac
"""
    )
    fake_aws.chmod(0o755)
    import os
    for env_override, expected_msg in (
        ({"FAIL_LT": "1"}, "describe-launch-template-versions failed"),
        ({"FAIL_INST": "1"}, "describe-instances failed"),
    ):
        aws_log.write_text("")
        env = os.environ.copy()
        env.update({"PATH": f"{fake_bin}:{env['PATH']}", "FAKE_AWS_LOG": str(aws_log), **env_override})
        res = subprocess.run(["bash", str(PRUNE_SCRIPT_PATH)], env=env, text=True, capture_output=True, check=False)
        assert res.returncode == 0
        assert expected_msg in res.stdout
        assert "deregister-image" not in aws_log.read_text()
