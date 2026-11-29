#!/usr/bin/env python3
"""Convert Ascend output tensors to physical units and align them to CSV rows."""

import argparse
import csv
import json
import math
import struct
from pathlib import Path

from model_and_data import load_telemetry


def export(csv_path, manifest_path, binary_path, destination, representative):
    timestamps, raw = load_telemetry(csv_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    windows, channels, _, positions = manifest["reference"]["shape"]
    starts = manifest["source_row_start_indices"]
    center_temperature, center_humidity = manifest["input"]["centers"]
    scale_temperature, scale_humidity = manifest["input"]["scales"]
    offset = manifest["output_center_offset"]
    data = binary_path.read_bytes()
    if windows != len(starts) or channels != 4 or len(data) != windows * channels * positions * 4:
        raise ValueError("NPU output tensor does not match the manifest")
    if timestamps and len(timestamps) < manifest["csv_readings"]:
        raise ValueError("the source CSV has fewer records than the manifest")
    values = struct.unpack(f"<{windows * channels * positions}f", data)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("NPU output has a non-finite value")

    def feature(window, channel, position):
        return values[(window * channels + channel) * positions + position]

    selected = range(windows)
    if representative:
        selected = [max(selected, key=lambda window: max(
            abs(feature(window, 3, position)) for position in range(positions)
        ))]
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "window", "source_row_zero_based", "elapsed_s", "temperature_c", "humidity_pct",
            "temperature_mean_5_c", "humidity_mean_5_pct",
            "temperature_deviation_9_c", "humidity_deviation_9_pp",
        ])
        for window in selected:
            first = starts[window]
            if not 0 <= first < len(raw) - offset - positions:
                raise ValueError("the source CSV does not contain the requested window")
            for position in range(positions):
                row = first + offset + position
                temperature, humidity = raw[row]
                writer.writerow([
                    window, row, (timestamps[row] - timestamps[first]).total_seconds(),
                    temperature, humidity,
                    f"{center_temperature + scale_temperature * feature(window, 0, position):.6f}",
                    f"{center_humidity + scale_humidity * feature(window, 1, position):.6f}",
                    f"{scale_temperature * feature(window, 2, position):.6f}",
                    f"{scale_humidity * feature(window, 3, position):.6f}",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_bin", type=Path)
    parser.add_argument("features_csv", type=Path)
    parser.add_argument("--representative", action="store_true")
    args = parser.parse_args()
    export(args.csv, args.manifest, args.output_bin, args.features_csv, args.representative)


if __name__ == "__main__":
    main()
