#!/usr/bin/env python3
"""Export Atlas monotonic stage timings or perf CPU samples as Chrome Trace JSON."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re


PERF_HEADER = re.compile(r"^\S+\s+(\d+)/(\d+)\s+(\d+\.\d+):\s+task-clock:u:\s*$")
PERF_FRAME = re.compile(r"^\s+([0-9a-f]+)\s+(.*?)\s+\((.*)\)$")
SYMBOL_BLOCK = re.compile(r"(?m)^0x([0-9a-f]+)\n((?:(?!0x).+\n?)*)")
PROJECT_BINARY = "benchmark-atlas-profile"


def metadata(name, label, process, thread=0):
    return {"ph": "M", "name": name, "pid": process, "tid": thread, "args": {"name": label}}


def classify_frames(frames, symbols):
    application = []
    stack = []
    for line in frames:
        parsed = PERF_FRAME.fullmatch(line)
        if not parsed:
            continue
        address, label, dso = parsed.groups()
        module = Path(dso).name
        if module == PROJECT_BINARY:
            resolved = symbols.get(int(address, 16), "")
            application.append(resolved)
            if resolved:
                label = resolved.splitlines()[0]
        stack.append("{} ({})".format(label, module))

    observed = "\n".join(application)
    leaf = application[0] if application else ""
    if "scalar_distribution" in leaf:
        phase = "Scalar reduction"
    elif "neon_distribution" in leaf:
        phase = "NEON reduction"
    elif "read_history" in observed or "csv_number" in observed:
        phase = "CSV parsing"
    elif re.search(r"benchmark\.cpp:32[0-4]", observed):
        phase = "Input expansion"
    else:
        phase = "Runtime / other"
    return phase, stack


def perf_events(inputs, source_lines):
    symbols = {int(address, 16): labels for address, labels in
               SYMBOL_BLOCK.findall(source_lines.read_text(encoding="utf-8"))}
    rows = []
    run_by_process = {}
    for run, path in enumerate(inputs, start=1):
        for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
            header, *frames = block.splitlines()
            match = PERF_HEADER.fullmatch(header)
            if not match:
                raise ValueError("Unexpected perf sample header in {}: {}".format(path, header))
            process, thread = map(int, match.group(1, 2))
            timestamp = int(Decimal(match[3]) * 1_000_000)
            phase, stack = classify_frames(frames, symbols)
            run_by_process[process] = run
            rows.append((timestamp, process, thread, phase, stack))
    if not rows:
        raise ValueError("Input contained no CPU samples")

    origin = min(row[0] for row in rows)
    events = [metadata("process_name", "Atlas CPU benchmark · run {}".format(run), process)
              for process, run in sorted(run_by_process.items())]
    for process, thread in sorted({(row[1], row[2]) for row in rows}):
        role = "Main thread" if process == thread else "Worker thread"
        events.append(metadata("thread_name", "{} {}".format(role, thread), process, thread))
    for timestamp, process, thread, phase, stack in sorted(rows):
        events.append({
            "ph": "I", "s": "t", "cat": "Linux perf sample", "name": phase,
            "ts": timestamp - origin, "pid": process, "tid": thread,
            "args": {"call_stack": "\n".join(stack)},
        })
    return events


def timing_events(path, process_label, steady_runs):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"name", "tid", "start_ns", "end_ns"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected CSV columns name, tid, start_ns and end_ns")
        rows = []
        for row in reader:
            start = int(row["start_ns"])
            end = int(row["end_ns"])
            thread = int(row["tid"])
            if start < 0 or end <= start or thread < 0 or not row["name"]:
                raise ValueError("Invalid interval on line {}".format(reader.line_num))
            args = {key: value for key, value in row.items() if key not in required}
            if "iteration" in args:
                args["iteration"] = int(args["iteration"])
            if steady_runs is not None and not 0 <= args.get("iteration", -1) < steady_runs:
                continue
            rows.append((start, end, thread, row["name"], args))
    if not rows:
        raise ValueError("Input contained no measured stage intervals")

    origin = min(row[0] for row in rows)
    events = [metadata("process_name", process_label, 1)]
    for thread in sorted({row[2] for row in rows}):
        label = "AscendCL caller" if thread == 1 else "Thread {}".format(thread)
        events.append(metadata("thread_name", label, 1, thread))
    for start, end, thread, name, args in sorted(rows, key=lambda row: (row[0], -row[1])):
        events.append({
            "ph": "X", "cat": "Application timing", "name": name,
            "ts": (start - origin) / 1000, "dur": (end - start) / 1000,
            "pid": 1, "tid": thread, "args": args,
        })
    return events


def msprof_task_events(path):
    native = json.loads(path.read_text(encoding="utf-8"))
    tasks = [event for event in native if event.get("ph") == "X"
             and event.get("args", {}).get("Task Type") == "AI_CORE"]
    if not tasks:
        raise ValueError("Input contained no native msprof AI_CORE tasks")
    origin = min(event["ts"] for event in tasks)
    process = 1
    lane_names = ("Precision conversion", "Layout conversion", "Temporal convolution")
    events = [metadata("process_name", "Ascend 310 · native msprof", process)]
    events.extend(metadata("thread_name", name, process, lane)
                  for lane, name in enumerate(lane_names, start=1))
    for task in sorted(tasks, key=lambda event: event["ts"]):
        original = task["name"]
        if "Cast" in original:
            lane, name = 1, "Cast"
        elif "TransData" in original:
            lane, name = 2, "TransData"
        else:
            lane, name = 3, original
            if name == "temporal_features":
                name = "Conv2D · temporal_features"
        events.append({
            **task, "pid": process, "tid": lane, "ts": round(task["ts"] - origin, 6),
            "cat": "Native msprof task", "name": name,
            "args": {**task["args"], "Operator": original, "Original stream": task["tid"]},
        })
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    timing = modes.add_parser("timing", help="convert CSV intervals measured by the application")
    timing.add_argument("input", type=Path)
    timing.add_argument("output", type=Path)
    timing.add_argument("--process-label", default="Atlas AscendCL application")
    timing.add_argument("--steady-runs", type=int, metavar="N",
                        help="keep measured iterations 0 through N−1 for a close-up timeline")
    cpu = modes.add_parser("perf", help="convert timestamped task-clock:u sample call stacks")
    cpu.add_argument("source_lines", type=Path, help="addr2line -a -f -C -i output")
    cpu.add_argument("output", type=Path)
    cpu.add_argument("input", nargs="+", type=Path, help="timestamped perf script outputs")
    native = modes.add_parser("msprof", help="group actual AI Core intervals by operator type")
    native.add_argument("input", type=Path, help="native CANN task_time JSON export")
    native.add_argument("output", type=Path)
    options = parser.parse_args()
    if options.mode == "timing":
        if options.steady_runs is not None and options.steady_runs < 1:
            parser.error("--steady-runs must be positive")
        events = timing_events(options.input, options.process_label, options.steady_runs)
    elif options.mode == "perf":
        events = perf_events(options.input, options.source_lines)
    elif options.mode == "msprof":
        events = msprof_task_events(options.input)
    else:
        parser.error("choose the timing, perf or msprof subcommand")
    with options.output.open("w", encoding="utf-8") as stream:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, stream,
                  ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
