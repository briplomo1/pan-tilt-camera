"""Run the study's SageMaker training and quantization jobs (infra/aws/jobs.yaml) from the laptop.

    python tools/aws/jobs.py list                 # every job, its status and its last run
    python tools/aws/jobs.py run float-S --wait
    python tools/aws/jobs.py run qat-S-QC --no-spot
    python tools/aws/jobs.py status [job]         # last run of a job (or all)
    python tools/aws/jobs.py logs <job>           # CloudWatch log of its last run
    python tools/aws/jobs.py stop <job> [--name RUN]  # stop its last run (or a named one)
    python tools/aws/jobs.py fetch <job> [--to DIR]   # download (and unpack) its output

What a run does:
  1. tars the code (tools/, tracked and new files) with a CODE_VERSION stamp and uploads it to
     s3://<bucket>/code/<hash>.tar.gz; the image is never rebuilt for a code change
  2. resolves the inputs: "data" -> the dataset version (defaults.data); "jobs/<job>" -> the
     output of that job's last successful run
  3. starts the job with the image digest recorded in infra/aws/images.json, entrypoint pt-run
  4. appends the run to results/aws/jobs.jsonl (job name, code hash, git commit, image, inputs)

Outputs: each job writes to /opt/ml/model -> s3://<bucket>/jobs/<job>/<run>/output/model.tar.gz.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Job logs carry progress bars and non-ASCII text; a Windows console code page must not crash on them
sys.stdout.reconfigure(errors="replace")

from tools.aws.common import (INFRA, JOBS_RECORD, ROOT, append_record, bucket, client, images,  # noqa: E402
                              now, s3_uri, stack_outputs)

CODE_PATHS = ["tools", "infra/aws/rows"]   # the row recipes are read inside the job (tools/train/recipe.py)
TERMINAL = {"Completed", "Failed", "Stopped"}


def config() -> dict:
    return yaml.safe_load((INFRA / "jobs.yaml").read_text())


def job_spec(name: str) -> tuple[dict, dict]:
    cfg = config()
    if name not in cfg["jobs"]:
        raise SystemExit(f"No job '{name}' in infra/aws/jobs.yaml (python tools/aws/jobs.py list)")
    return cfg["jobs"][name], cfg["defaults"]


def runs() -> list[dict]:
    if not JOBS_RECORD.exists():
        return []
    return [json.loads(line) for line in JOBS_RECORD.read_text(encoding="utf-8").splitlines() if line.strip()]


def last_run(job: str, succeeded: bool = False) -> dict | None:
    for run in reversed(runs()):
        if run["job"] != job:
            continue
        if not succeeded or describe(run)["status"] == "Completed":
            return run
    return None


def describe(run: dict) -> dict:
    d = client("sagemaker").describe_training_job(TrainingJobName=run["name"])
    return {"status": d["TrainingJobStatus"], "detail": d.get("SecondaryStatus", ""),
            "reason": d.get("FailureReason", ""), "billable_s": d.get("BillableTimeInSeconds"),
            "output": d.get("ModelArtifacts", {}).get("S3ModelArtifacts")}


# --- code ------------------------------------------------------------------------------------

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def code_tarball() -> tuple[bytes, str, dict]:
    files = [f for f in git("ls-files", "-co", "--exclude-standard", "--", *CODE_PATHS).splitlines()
             if "__pycache__" not in f and (ROOT / f).is_file()]
    commit = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", *CODE_PATHS))
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode())
        h.update((ROOT / f).read_bytes())
    code_hash = h.hexdigest()[:12]
    version = {"code_hash": code_hash, "commit": commit, "dirty": dirty, "files": len(files)}

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for f in sorted(files):
            tar.add(ROOT / f, arcname=f)
        stamp = json.dumps(version).encode()
        info = tarfile.TarInfo("CODE_VERSION")
        info.size = len(stamp)
        tar.addfile(info, io.BytesIO(stamp))
    return buffer.getvalue(), code_hash, version


def upload_code() -> tuple[str, dict]:
    data, code_hash, version = code_tarball()
    key = f"code/{code_hash}/code.tar.gz"
    client("s3").put_object(Bucket=bucket(), Key=key, Body=data)
    return s3_uri(f"code/{code_hash}/"), version


# --- inputs ----------------------------------------------------------------------------------

def resolve_input(value: str, defaults: dict) -> str:
    if value == "data":
        return s3_uri(defaults["data"] + "/")
    if value.startswith("jobs/"):
        upstream = value.split("/", 1)[1]
        run = last_run(upstream, succeeded=True)
        if not run:
            raise SystemExit(f"Input '{value}': {upstream} has no successful run yet")
        output = describe(run)["output"] or run["output"]
        return output.rsplit("/", 1)[0] + "/" if output.endswith(".tar.gz") else output
    return s3_uri(value)


def check_needs(spec: dict) -> None:
    missing = [n for n in spec.get("needs", []) if not last_run(n, succeeded=True)]
    if missing:
        raise SystemExit(f"Needs a successful run of: {', '.join(missing)} (or --ignore-needs)")


# --- run -------------------------------------------------------------------------------------

def run_job(job: str, args) -> dict:
    spec, defaults = job_spec(job)
    module_file = ROOT / (spec["module"].replace(".", "/") + ".py")
    if not module_file.exists():
        raise SystemExit(f"{job}: {spec['module']} isn't written yet (status: {spec.get('status')})")
    if not args.ignore_needs:
        check_needs(spec)

    image = images()[spec["image"]]
    instance = args.instance or spec.get("instance", defaults["instance"])
    spot = spec.get("spot", defaults["spot"]) and not args.no_spot
    runtime_s = int(float(spec.get("max_runtime_h", defaults["max_runtime_h"])) * 3600)
    volume = int(spec.get("volume_gb", defaults["volume_gb"]))
    name = f"pt-{job}-{time.strftime('%m%d-%H%M%S')}"[:63].replace("_", "-")
    code_uri, version = upload_code()
    inputs = {ch: resolve_input(v, defaults) for ch, v in (spec.get("inputs") or {}).items()}
    arguments = [spec["module"], *[str(a) for a in spec.get("args", [])], *args.extra]
    env = {"PT_JOB": job, "PT_RUN": name, "PT_KIND": "training", "PT_CODE": json.dumps(version),
           "PT_DATA_VERSION": defaults["data"], "PT_IMAGE_URI": image["uri"]}
    role = stack_outputs()["SageMakerRoleArn"]
    sm = client("sagemaker")

    if args.dry_run:
        print(json.dumps({"name": name, "instance": instance, "spot": spot, "image": image["uri"],
                          "arguments": arguments, "inputs": inputs, "code": code_uri}, indent=2))
        return {}

    channels = [{"ChannelName": "code", "DataSource": {"S3DataSource": {
        "S3DataType": "S3Prefix", "S3Uri": code_uri, "S3DataDistributionType": "FullyReplicated"}},
        "InputMode": "File"}]
    for ch, uri in inputs.items():
        channels.append({"ChannelName": ch, "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}},
            "InputMode": "File"})          # copied once: training reads every image every epoch
    request = dict(
        TrainingJobName=name, RoleArn=role,
        AlgorithmSpecification={"TrainingImage": image["uri"], "TrainingInputMode": "File",
                                "ContainerEntrypoint": ["pt-run"], "ContainerArguments": arguments},
        InputDataConfig=channels,
        OutputDataConfig={"S3OutputPath": s3_uri(f"jobs/{job}/")},
        ResourceConfig={"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": volume},
        StoppingCondition={"MaxRuntimeInSeconds": runtime_s},
        Environment=env,
        Tags=[{"Key": "project", "Value": "pan-tilt"}, {"Key": "job", "Value": job}],
    )
    if spot:
        request["EnableManagedSpotTraining"] = True
        request["StoppingCondition"]["MaxWaitTimeInSeconds"] = runtime_s * 2
        request["CheckpointConfig"] = {"S3Uri": s3_uri(f"jobs/{job}/checkpoints/{name}/"),
                                       "LocalPath": "/opt/ml/checkpoints"}
    sm.create_training_job(**request)
    output = s3_uri(f"jobs/{job}/{name}/output/model.tar.gz")
    run = {"time": now(), "job": job, "name": name, "instance": instance, "spot": spot,
           "image": image["uri"], "code": version, "arguments": arguments, "inputs": inputs, "output": output}
    append_record(JOBS_RECORD, run)
    print(f"Started {name} ({instance}{', spot' if spot else ''})")
    return run


LOG_GROUP = "/aws/sagemaker/TrainingJobs"


def print_logs(run: dict, tokens: dict | None = None) -> dict:
    logs = client("logs")
    tokens = {} if tokens is None else tokens
    try:
        streams = logs.describe_log_streams(logGroupName=LOG_GROUP, logStreamNamePrefix=run["name"])["logStreams"]
    except logs.exceptions.ResourceNotFoundException:
        return tokens
    for s in streams:
        kwargs = {"logGroupName": LOG_GROUP, "logStreamName": s["logStreamName"], "startFromHead": True}
        if s["logStreamName"] in tokens:
            kwargs["nextToken"] = tokens[s["logStreamName"]]
        while True:
            page = logs.get_log_events(**kwargs)
            for e in page["events"]:
                print(e["message"])
            if page["nextForwardToken"] == kwargs.get("nextToken"):
                break
            kwargs["nextToken"] = page["nextForwardToken"]
        tokens[s["logStreamName"]] = kwargs.get("nextToken")
    return tokens


def wait(run: dict) -> str:
    tokens: dict = {}
    last = None
    while True:
        d = describe(run)
        state = f"{d['status']} {d['detail']}".strip()
        if state != last:
            print(f"[{now()}] {run['name']}: {state}")
            last = state
        tokens = print_logs(run, tokens)
        if d["status"] in TERMINAL:
            if d["reason"]:
                print(f"Reason: {d['reason']}")
            if d["billable_s"]:
                print(f"Billable: {d['billable_s']} s")
            return d["status"]
        time.sleep(30)


def fetch(job: str, dest: Path | None) -> None:
    run = last_run(job)
    if not run:
        raise SystemExit(f"{job} has never run")
    d = describe(run)
    if d["status"] != "Completed":
        raise SystemExit(f"{run['name']} is {d['status']}")
    s3 = client("s3")
    dest = dest or ROOT / "results" / "aws" / run["name"]
    dest.mkdir(parents=True, exist_ok=True)
    uri = d["output"] or run["output"]
    bkt, _, key = uri.removeprefix("s3://").partition("/")
    if key.endswith(".tar.gz"):
        body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
            tar.extractall(dest, filter="data")
    else:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bkt, Prefix=key):
            for obj in page.get("Contents", []):
                target = dest / obj["Key"][len(key):].lstrip("/")
                target.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bkt, obj["Key"], str(target))
    print(f"{run['name']} -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("job")
    r.add_argument("--wait", action="store_true")
    r.add_argument("--instance", help="instance type (default: defaults.instance in jobs.yaml)")
    r.add_argument("--no-spot", action="store_true")
    r.add_argument("--ignore-needs", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("extra", nargs="*", help="extra module arguments (after --)")
    for cmd in ("status", "logs"):
        s = sub.add_parser(cmd)
        s.add_argument("job", nargs="?" if cmd == "status" else None)
    f = sub.add_parser("fetch")
    f.add_argument("job")
    f.add_argument("--to", type=Path)
    st = sub.add_parser("stop")
    st.add_argument("job")
    st.add_argument("--name", help="a specific run of the job (default: its last run)")
    # Everything after "--" goes to the job's module (argparse can't mix it with options before it)
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if args.command == "run":
        args.extra = [*args.extra, *extra]

    if args.command == "list":
        cfg = config()
        for job, spec in cfg["jobs"].items():
            run = last_run(job)
            last = f"{run['name']}" if run else "-"
            print(f"{job:<12} {spec['image']:<5} {spec.get('status', ''):<8} {last}")
    elif args.command == "run":
        run = run_job(args.job, args)
        if run and args.wait:
            status = wait(run)
            sys.exit(0 if status == "Completed" else 1)
    elif args.command == "status":
        jobs = [args.job] if args.job else list(config()["jobs"])
        for job in jobs:
            run = last_run(job)
            if run:
                d = describe(run)
                print(f"{job:<15} {run['name']:<40} {d['status']} {d['detail']} {d['reason']}".rstrip())
    elif args.command == "stop":
        run = last_run(args.job)
        name = args.name or (run["name"] if run else None)
        if not name:
            raise SystemExit(f"{args.job} has never run")
        client("sagemaker").stop_training_job(TrainingJobName=name)
        print(f"Stopping {name}")
    elif args.command == "logs":
        run = last_run(args.job)
        if not run:
            raise SystemExit(f"{args.job} has never run")
        print_logs(run)
    elif args.command == "fetch":
        fetch(args.job, args.to)


if __name__ == "__main__":
    main()
