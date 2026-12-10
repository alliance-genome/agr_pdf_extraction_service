"""Static security and architecture validation tests for PDFX v2 CloudFormation stack."""

from __future__ import annotations

from pathlib import Path
import yaml


STACK_PATH = Path(__file__).resolve().parent.parent / "deploy" / "aws" / "v2" / "pdfx-v2-stack.yaml"


class _CfnLoader(yaml.SafeLoader):
    pass


for _tag in ("!Sub", "!Ref", "!GetAtt", "!Not", "!Equals", "!If", "!FindInMap", "!Join", "!Select"):
    _CfnLoader.add_constructor(
        _tag,
        lambda loader, node, tag=_tag: {
            tag: loader.construct_scalar(node)
            if isinstance(node, yaml.ScalarNode)
            else loader.construct_sequence(node)
            if isinstance(node, yaml.SequenceNode)
            else loader.construct_mapping(node)
        },
    )


def _load_template() -> dict:
    with STACK_PATH.open("r", encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_CfnLoader)


def _flatten_strings(obj) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_flatten_strings(item))
    return out


def test_v2_iam_policy_excludes_wildcard_and_v1_secrets():
    tpl = _load_template()
    role = tpl["Resources"]["HostRole"]["Properties"]
    statements = role["Policies"][0]["PolicyDocument"]["Statement"]

    ssm_stmt = next(s for s in statements if isinstance(s, dict) and s.get("Sid") == "ReadExplicitSafeSsmParametersOnly")
    ssm_resources = _flatten_strings(ssm_stmt["Resource"])

    # Never allow wildcard /pdfx/* or OpenAI backend-env or DB migrate master DSN!
    for res in ssm_resources:
        assert not res.endswith("/${SharedSsmPath}/*"), f"Wildcard shared SSM forbidden: {res}"
        assert "backend-env" not in res
        assert "database-url-migrate" not in res
        assert "openai" not in res.lower()

    # Must explicitly Deny v1 backend-env & database-url-migrate (overriding AmazonSSMManagedInstanceCore!)
    deny_stmt = next(
        s
        for s in statements
        if isinstance(s, dict) and s.get("Sid") == "ExplicitlyDenyV1SecretsAndMigrationCredentials"
    )
    assert deny_stmt["Effect"] == "Deny"
    deny_resources = _flatten_strings(deny_stmt["Resource"])
    assert any("backend-env" in r for r in deny_resources)
    assert any("database-url-migrate" in r for r in deny_resources)

    # DnsRecord must be gated on ShouldCreateDnsRecord for safe cutover reuse
    assert tpl["Resources"]["DnsRecord"]["Condition"] == "ShouldCreateDnsRecord"

    # DeleteObject / AbortMultipartUpload MUST be scoped ONLY to v2 queue uploads, never audit history
    del_stmt = next(
        s for s in statements if isinstance(s, dict) and s.get("Sid") == "DeleteOnlyV2QueueUploadsNeverAuditHistory"
    )
    del_resources = _flatten_strings(del_stmt["Resource"])
    assert len(del_resources) == 1
    assert del_resources[0].endswith("/pdfx-proxy-queue/payloads/v2/*")
    assert "pdfx/audit" not in del_resources[0]


def test_v2_host_sg_is_alb_only_and_rds_ingress_is_explicit():
    tpl = _load_template()
    sg = tpl["Resources"]["HostSecurityGroup"]["Properties"]
    ingress = sg["SecurityGroupIngress"]
    assert len(ingress) == 1
    assert ingress[0]["FromPort"] == 8080
    assert ingress[0]["ToPort"] == 8080
    assert ingress[0]["SourceSecurityGroupId"] == {"!Ref": "AlbSecurityGroupId"}

    rds_rule = tpl["Resources"]["RdsIngressFromV2Host"]["Properties"]
    assert rds_rule["FromPort"] == 5432
    assert rds_rule["ToPort"] == 5432
    assert rds_rule["SourceSecurityGroupId"] == {"!Ref": "HostSecurityGroup"}


def test_v2_launch_template_enforces_imdsv2_fast_ebs_and_mixed_instances():
    tpl = _load_template()
    lt = tpl["Resources"]["HostLaunchTemplate"]["Properties"]["LaunchTemplateData"]
    assert lt["MetadataOptions"]["HttpTokens"] == "required"
    assert lt["MetadataOptions"]["HttpPutResponseHopLimit"] == 1

    ebs = lt["BlockDeviceMappings"][0]["Ebs"]
    assert ebs["VolumeSize"] == 80
    assert ebs["VolumeType"] == "gp3"
    assert ebs["VolumeInitializationRate"] == 300
    assert ebs["Encrypted"] is True

    asg = tpl["Resources"]["HostAutoScalingGroup"]["Properties"]
    assert asg["MaxSize"] == 2
    assert asg["HealthCheckType"] == "ELB"
    assert asg["HealthCheckGracePeriod"] == 600
    overrides = [o["InstanceType"] for o in asg["MixedInstancesPolicy"]["LaunchTemplate"]["Overrides"]]
    assert overrides[0] == {"!Ref": "PrimaryInstanceType"}
    assert "g4dn.2xlarge" in overrides

    # Required Alliance cost tags on ASG
    tag_keys = {t["Key"] for t in asg["Tags"]}
    assert {"Team", "Project", "Environment", "Owner", "Ticket"}.issubset(tag_keys)

    # CloudWatch HealthyHostCount alarm MUST include both TargetGroup and LoadBalancer dimensions
    alarm = tpl["Resources"]["UnhealthyHostAlarm"]["Properties"]
    dim_names = {d["Name"] for d in alarm["Dimensions"]}
    assert dim_names == {"TargetGroup", "LoadBalancer"}

