"""Run container tasks on ECS Fargate (infra/aws/tasks.yaml): the dataset build and the CPU checks.

    python tools/aws/tasks.py list
    python tools/aws/tasks.py run envcheck-tflm --wait
    python tools/aws/tasks.py run data-build --wait
    python tools/aws/tasks.py status [task] | logs <task> | stop <task>

A run uploads the code (same tarball as tools/aws/jobs.py), registers a task definition with the
image digest from infra/aws/images.json and the task's CPU / memory / disk, and starts it in the
account's default VPC with a public IP (it downloads datasets from the internet; nothing listens).
Inside, pt-run fetches the code, pulls the inputs, runs the module and pushes /work/output to S3.
Runs are recorded in results/aws/tasks.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Job logs carry progress bars and non-ASCII text; a Windows console code page must not crash on them
sys.stdout.reconfigure(errors="replace")

from tools.aws.common import INFRA, ROOT, append_record, client, images, now, s3_uri, stack_outputs  # noqa: E402
from tools.aws.jobs import code_tarball  # noqa: E402

TASKS_RECORD = ROOT / "results" / "aws" / "tasks.jsonl"
CONTAINER = "task"


def config() -> dict:
    return yaml.safe_load((INFRA / "tasks.yaml").read_text())


def runs() -> list[dict]:
    if not TASKS_RECORD.exists():
        return []
    return [json.loads(line) for line in TASKS_RECORD.read_text(encoding="utf-8").splitlines() if line.strip()]


def last_run(task: str) -> dict | None:
    return next((r for r in reversed(runs()) if r["task"] == task), None)


def network() -> dict:
    ec2 = client("ec2")
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"]
    if not vpcs:
        raise SystemExit("No default VPC in this region; create one (aws ec2 create-default-vpc)")
    vpc = vpcs[0]["VpcId"]
    subnets = [s["SubnetId"] for s in ec2.describe_subnets(
        Filters=[{"Name": "vpc-id", "Values": [vpc]}, {"Name": "default-for-az", "Values": ["true"]}])["Subnets"]]
    groups = ec2.describe_security_groups(
        Filters=[{"Name": "vpc-id", "Values": [vpc]}, {"Name": "group-name", "Values": ["default"]}])["SecurityGroups"]
    return {"subnets": subnets, "securityGroups": [groups[0]["GroupId"]], "assignPublicIp": "ENABLED"}


def run_task(task: str, args) -> dict:
    cfg = config()
    if task not in cfg["tasks"]:
        raise SystemExit(f"No task '{task}' in infra/aws/tasks.yaml")
    spec, defaults = cfg["tasks"][task], cfg["defaults"]
    if not (ROOT / (spec["module"].replace(".", "/") + ".py")).exists():
        raise SystemExit(f"{task}: {spec['module']} isn't written yet (status: {spec.get('status')})")

    outputs = stack_outputs()
    image = images()[spec["image"]]
    name = f"pt-{task}-{time.strftime('%m%d-%H%M%S')}"
    data, code_hash, version = code_tarball()
    code_key = f"code/{code_hash}/code.tar.gz"
    client("s3").put_object(Bucket=outputs["BucketName"], Key=code_key, Body=data)

    inputs = {}
    for ch, value in (spec.get("inputs") or {}).items():
        inputs[ch] = s3_uri((defaults["data"] if value == "data" else value) + "/")
    output = s3_uri((spec.get("output") or f"tasks/{task}/{name}") + "/")
    runtime_s = int(float(spec.get("max_runtime_h", defaults["max_runtime_h"])) * 3600)
    environment = {
        "PT_KIND": "task", "PT_JOB": task, "PT_RUN": name, "PT_CODE": json.dumps(version),
        "PT_CODE_S3": s3_uri(code_key), "PT_INPUTS": json.dumps(inputs), "PT_OUTPUT_S3": output,
        "PT_DATA_VERSION": defaults["data"], "PT_IMAGE_URI": image["uri"], "PT_MAX_RUNTIME_S": str(runtime_s),
    }
    command = [spec["module"], *[str(a) for a in spec.get("args", [])], *args.extra]
    cpu = str(spec.get("cpu", defaults["cpu"]))
    memory = str(spec.get("memory", defaults["memory"]))
    disk = int(spec.get("ephemeral_gb", defaults["ephemeral_gb"]))

    if args.dry_run:
        print(json.dumps({"name": name, "image": image["uri"], "command": command, "cpu": cpu, "memory": memory,
                          "disk_gb": disk, "inputs": inputs, "output": output}, indent=2))
        return {}

    ecs = client("ecs")
    definition = ecs.register_task_definition(
        family=f"{stack_outputs()['TaskClusterName']}-{task}",
        requiresCompatibilities=["FARGATE"], networkMode="awsvpc", cpu=cpu, memory=memory,
        runtimePlatform={"cpuArchitecture": "X86_64", "operatingSystemFamily": "LINUX"},
        ephemeralStorage={"sizeInGiB": disk},
        executionRoleArn=outputs["TaskExecutionRoleArn"], taskRoleArn=outputs["TaskRoleArn"],
        containerDefinitions=[{
            "name": CONTAINER, "image": image["uri"], "essential": True, "command": command,
            "environment": [{"name": k, "value": v} for k, v in environment.items()],
            "logConfiguration": {"logDriver": "awslogs", "options": {
                "awslogs-group": outputs["TaskLogGroup"], "awslogs-region": client("ecs").meta.region_name,
                "awslogs-stream-prefix": task}},
        }],
        tags=[{"key": "project", "value": "pan-tilt"}],
    )["taskDefinition"]["taskDefinitionArn"]
    started = ecs.run_task(
        cluster=outputs["TaskClusterName"], launchType="FARGATE", taskDefinition=definition, count=1,
        networkConfiguration={"awsvpcConfiguration": network()}, startedBy=name[:36],
        tags=[{"key": "project", "value": "pan-tilt"}, {"key": "task", "value": task}],
    )
    if started.get("failures"):
        raise SystemExit(f"run_task failed: {started['failures']}")
    arn = started["tasks"][0]["taskArn"]
    run = {"time": now(), "task": task, "name": name, "arn": arn, "definition": definition, "image": image["uri"],
           "code": version, "command": command, "cpu": cpu, "memory": memory, "disk_gb": disk,
           "inputs": inputs, "output": output, "max_runtime_s": runtime_s}
    append_record(TASKS_RECORD, run)
    print(f"Started {name}: {int(cpu) // 1024} vCPU, {int(memory) // 1024} GB, {disk} GB disk -> {output}")
    return run


def describe(run: dict) -> dict:
    task = client("ecs").describe_tasks(cluster=stack_outputs()["TaskClusterName"], tasks=[run["arn"]])["tasks"]
    if not task:
        return {"status": "GONE", "exit": None, "reason": "task no longer listed (ECS keeps stopped tasks ~1 h)"}
    t = task[0]
    container = t["containers"][0] if t.get("containers") else {}
    return {"status": t["lastStatus"], "exit": container.get("exitCode"),
            "reason": t.get("stoppedReason", "") or container.get("reason", "")}


def print_logs(run: dict, token: str | None = None) -> str | None:
    logs = client("logs")
    stream = f"{run['task']}/{CONTAINER}/{run['arn'].rsplit('/', 1)[1]}"
    kwargs = {"logGroupName": stack_outputs()["TaskLogGroup"], "logStreamName": stream, "startFromHead": True}
    if token:
        kwargs["nextToken"] = token
    try:
        while True:
            page = logs.get_log_events(**kwargs)
            for e in page["events"]:
                print(e["message"])
            if page["nextForwardToken"] == kwargs.get("nextToken"):
                return kwargs.get("nextToken")
            kwargs["nextToken"] = page["nextForwardToken"]
    except logs.exceptions.ResourceNotFoundException:
        return token


def wait(run: dict) -> bool:
    token, last = None, None
    deadline = time.monotonic() + run["max_runtime_s"] + 600
    while True:
        d = describe(run)
        if d["status"] != last:
            print(f"[{now()}] {run['name']}: {d['status']}")
            last = d["status"]
        token = print_logs(run, token)
        if d["status"] in ("STOPPED", "GONE"):
            print(f"Exit code {d['exit']}{': ' + d['reason'] if d['reason'] else ''}")
            return d["exit"] == 0
        if time.monotonic() > deadline:
            stop(run, "max runtime exceeded")
        time.sleep(20)


def stop(run: dict, reason: str = "stopped from tools/aws/tasks.py") -> None:
    client("ecs").stop_task(cluster=stack_outputs()["TaskClusterName"], task=run["arn"], reason=reason)
    print(f"Stopping {run['name']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--wait", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("extra", nargs="*", help="extra module arguments (after --)")
    for cmd in ("status", "logs", "stop"):
        s = sub.add_parser(cmd)
        s.add_argument("task", nargs="?" if cmd == "status" else None)
    args = parser.parse_args()

    if args.command == "list":
        for task, spec in config()["tasks"].items():
            run = last_run(task)
            print(f"{task:<14} {spec['image']:<5} {spec.get('status', ''):<8} {run['name'] if run else '-'}")
        return
    if args.command == "run":
        run = run_task(args.task, args)
        if run and args.wait:
            sys.exit(0 if wait(run) else 1)
        return
    tasks = [args.task] if args.task else list(config()["tasks"])
    for task in tasks:
        run = last_run(task)
        if not run:
            if args.task:
                raise SystemExit(f"{task} has never run")
            continue
        if args.command == "status":
            d = describe(run)
            print(f"{task:<14} {run['name']:<36} {d['status']} exit={d['exit']} {d['reason']}".rstrip())
        elif args.command == "logs":
            print_logs(run)
        else:
            stop(run)


if __name__ == "__main__":
    main()
