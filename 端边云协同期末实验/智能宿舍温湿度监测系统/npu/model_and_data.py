#!/usr/bin/env python3
"""Build a fixed-filter ONNX graph and its real dorm telemetry input batch."""

import argparse
import csv
import json
import math
import struct
from datetime import datetime
from pathlib import Path


BATCH_SIZE = 256
WINDOW_SIZE = 32
WINDOW_STRIDE = 16
KERNEL_WIDTH = 9
VALID_POSITIONS = WINDOW_SIZE - KERNEL_WIDTH + 1
CENTER = (27.0, 25.0)
SCALE = (2.0, 10.0)
INPUT_CHANNELS = ["temperature_c", "humidity_pct"]
OUTPUT_CHANNELS = [
    "temperature_centered_5point_mean",
    "humidity_centered_5point_mean",
    "temperature_midpoint_minus_9point_mean",
    "humidity_midpoint_minus_9point_mean",
]


def read_timestamp(stamp):
    if stamp.endswith("Z"):
        stamp = stamp[:-1] + "+00:00"
    if hasattr(datetime, "fromisoformat"):
        return datetime.fromisoformat(stamp)
    # Ubuntu 18.04 ships Python 3.6, which requires the compact %z offset.
    if stamp[-6:-5] in ("+", "-") and stamp[-3:-2] == ":":
        stamp = stamp[:-3] + stamp[-2:]
    pattern = "%Y-%m-%dT%H:%M:%S.%f%z" if "." in stamp else "%Y-%m-%dT%H:%M:%S%z"
    return datetime.strptime(stamp, pattern)


def load_telemetry(csv_path):
    expected = {"timestamp", *INPUT_CHANNELS}
    timestamps = []
    values = []
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = expected.difference(reader.fieldnames or ())
        if missing:
            raise ValueError("CSV missing columns: " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, start=2):
            try:
                timestamp = read_timestamp(row["timestamp"].strip())
                if timestamp.utcoffset() is None:
                    raise ValueError("timestamp needs a timezone")
                reading = [float(row[name]) for name in INPUT_CHANNELS]
                if not all(math.isfinite(value) for value in reading):
                    raise ValueError("measurement must be finite")
            except (TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"CSV line {line}: {error}") from error
            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError(f"CSV line {line}: timestamps must strictly increase")
            timestamps.append(timestamp)
            values.append(reading)
    if len(values) < WINDOW_SIZE:
        raise ValueError(f"CSV needs at least {WINDOW_SIZE} readings")
    return timestamps, values


def choose_windows(timestamps, values, max_gap, batch_size):
    segment_starts = [0]
    for index, (left, right) in enumerate(zip(timestamps, timestamps[1:]), start=1):
        if (right - left).total_seconds() > max_gap:
            segment_starts.append(index)
    segment_ends = segment_starts[1:] + [len(timestamps)]
    candidates = [
        start
        for first, stop in zip(segment_starts, segment_ends)
        for start in range(first, stop - WINDOW_SIZE + 1, WINDOW_STRIDE)
    ]
    if len(candidates) < batch_size:
        raise ValueError(
            f"found {len(candidates)} eligible windows, need {batch_size}. "
            "use a longer telemetry recording or select the gap allowed by its cadence"
        )
    if batch_size == 1:
        final_candidate = candidates[-1]
        last_segment = next(stop for stop in segment_ends if stop > final_candidate)
        starts = [last_segment - WINDOW_SIZE]
    else:
        starts = [candidates[index * (len(candidates) - 1) // (batch_size - 1)]
                  for index in range(batch_size)]
    windows = [
        [
            [(row[channel] - CENTER[channel]) / SCALE[channel]
             for row in values[start : start + WINDOW_SIZE]]
            for channel in range(len(INPUT_CHANNELS))
        ]
        for start in starts
    ]
    return windows, starts, len(candidates)


def make_model(path, input_shape, output_shape):
    import onnx
    from onnx import TensorProto, helper

    inactive = [0.0] * KERNEL_WIDTH
    average = [0.0] * 2 + [1.0 / 5.0] * 5 + [0.0] * 2
    deviation = [-1.0 / 9.0] * KERNEL_WIDTH
    deviation[KERNEL_WIDTH // 2] += 1.0
    coefficients = (
        average + inactive + inactive + average +
        deviation + inactive + inactive + deviation
    )
    filters = helper.make_tensor("filters", TensorProto.FLOAT, [4, 2, 1, KERNEL_WIDTH],
                                 coefficients)

    graph = helper.make_graph(
        [
            helper.make_node(
                "Conv",
                ["telemetry", "filters"],
                ["features"],
                name="temporal_features",
                kernel_shape=[1, KERNEL_WIDTH],
                pads=[0, 0, 0, 0],
                strides=[1, 1],
            )
        ],
        "dorm_telemetry_features",
        [helper.make_tensor_value_info("telemetry", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, output_shape)],
        [filters],
    )
    model = helper.make_model(
        graph,
        producer_name="atlas-dorm-environment",
        opset_imports=[helper.make_operatorsetid("", 11)],
        ir_version=6,
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))


def write_tensors(output_dir, windows):
    input_values = [value for window in windows for channel in window for value in channel]
    input_format = f"<{len(input_values)}f"
    input_binary = struct.pack(input_format, *input_values)
    (output_dir / "input.bin").write_bytes(input_binary)

    # Compute the reference from the exact FP32 input written to the device file.
    input_values = struct.unpack(input_format, input_binary)
    output_values = []
    for start in range(0, len(input_values), WINDOW_SIZE * 2):
        channels = [input_values[start : start + WINDOW_SIZE],
                    input_values[start + WINDOW_SIZE : start + WINDOW_SIZE * 2]]
        for channel in channels:
            output_values.extend(sum(channel[offset + 2 : offset + 7]) / 5
                                 for offset in range(VALID_POSITIONS))
        for channel in channels:
            output_values.extend(channel[offset + 4] - sum(channel[offset : offset + 9]) / 9
                                 for offset in range(VALID_POSITIONS))
    (output_dir / "reference.bin").write_bytes(
        struct.pack(f"<{len(output_values)}f", *output_values)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--max-gap-seconds",
        type=float,
        default=30.0,
        help="maximum gap between adjacent readings in a window (default 30)",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="window batch size for model and tensors (default 256)")
    parser.add_argument("--input-only", action="store_true",
                        help="generate tensors without ONNX installed")
    args = parser.parse_args()
    if not math.isfinite(args.max_gap_seconds) or args.max_gap_seconds <= 0:
        parser.error("--max-gap-seconds must be finite and positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    try:
        timestamps, values = load_telemetry(args.telemetry_csv)
        windows, window_starts, candidate_count = choose_windows(
            timestamps, values, args.max_gap_seconds, args.batch_size
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_shape = [args.batch_size, 2, 1, WINDOW_SIZE]
    output_shape = [args.batch_size, 4, 1, VALID_POSITIONS]
    if not args.input_only:
        make_model(args.output_dir / "dorm_filter.onnx", input_shape, output_shape)
    write_tensors(args.output_dir, windows)
    manifest = {
        "csv_readings": len(values),
        "candidate_windows": candidate_count,
        "selected_windows": len(window_starts),
        "window_stride": WINDOW_STRIDE,
        "max_gap_seconds": args.max_gap_seconds,
        "input": {
            "file": "input.bin",
            "name": "telemetry",
            "shape": input_shape,
            "channels": INPUT_CHANNELS,
            "centers": CENTER,
            "scales": SCALE,
        },
        "reference": {
            "file": "reference.bin",
            "name": "features",
            "shape": output_shape,
            "channels": OUTPUT_CHANNELS,
        },
        "dtype": "little-endian float32",
        "output_center_offset": KERNEL_WIDTH // 2,
        "source_row_start_indices": window_starts,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(window_starts)} real windows from {candidate_count} candidates")


if __name__ == "__main__":
    main()
