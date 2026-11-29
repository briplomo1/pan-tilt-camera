"""Create or update the AWS resources of infra/aws/stack.yaml (one CloudFormation stack).

    python tools/aws/infra.py deploy      # create / update: bucket, ECR repos, SageMaker role, CodeBuild
    python tools/aws/infra.py status      # stack state and outputs

The bucket is kept if the stack is ever deleted (DeletionPolicy: Retain).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.aws.common import INFRA, client, settings  # noqa: E402


def deploy() -> None:
    cf = client("cloudformation")
    s = settings()
    body = (INFRA / "stack.yaml").read_text()
    params = [{"ParameterKey": "Prefix", "ParameterValue": s["prefix"]}]
    try:
        cf.describe_stacks(StackName=s["stack"])
        exists = True
    except cf.exceptions.ClientError:
        exists = False

    try:
        if exists:
            cf.update_stack(StackName=s["stack"], TemplateBody=body, Parameters=params,
                            Capabilities=["CAPABILITY_NAMED_IAM"])
            waiter, verb = cf.get_waiter("stack_update_complete"), "Updating"
        else:
            cf.create_stack(StackName=s["stack"], TemplateBody=body, Parameters=params,
                            Capabilities=["CAPABILITY_NAMED_IAM"], OnFailure="ROLLBACK")
            waiter, verb = cf.get_waiter("stack_create_complete"), "Creating"
    except cf.exceptions.ClientError as e:
        if "No updates are to be performed" in str(e):
            print("Stack is already up to date")
            status()
            return
        raise
    print(f"{verb} stack {s['stack']} in {s['region']}...")
    try:
        waiter.wait(StackName=s["stack"], WaiterConfig={"Delay": 10, "MaxAttempts": 90})
    except Exception:
        events = cf.describe_stack_events(StackName=s["stack"])["StackEvents"][:15]
        for e in events:
            if "FAILED" in e["ResourceStatus"]:
                print(f"  {e['LogicalResourceId']}: {e.get('ResourceStatusReason', '')}")
        raise SystemExit("Stack deployment failed")
    status()


def status() -> None:
    cf = client("cloudformation")
    stack = cf.describe_stacks(StackName=settings()["stack"])["Stacks"][0]
    print(f"{stack['StackName']}: {stack['StackStatus']}")
    for o in stack.get("Outputs", []):
        print(f"  {o['OutputKey']:<20} {o['OutputValue']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["deploy", "status"])
    args = parser.parse_args()
    deploy() if args.command == "deploy" else status()


if __name__ == "__main__":
    main()
