#!/usr/bin/env python3
"""Compare canonical little-endian N x 8 float32 liquid sample dumps, on CPU.

Fields are x,y,z,vx,vy,vz,density,pressure (SI). All tolerances are absolute
and default to zero. Passing these comparisons is NOT physical acceptance,
and even zero tolerance permits +0/-0 numeric equality without byte equality.
The separate bitwise_equal flag reports exact file-content equality.
"""
import argparse
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys


FIELDS = ("x", "y", "z", "vx", "vy", "vz", "density", "pressure")
GROUPS = ("position",) * 3 + ("velocity",) * 3 + ("density", "pressure")
F32_RECORD = struct.Struct("<8f")
U32_RECORD = struct.Struct("<8I")
RECORD_BYTES = 32
CHUNK_BYTES = RECORD_BYTES * 4096


def ulp_distance_bits(a, b):
    """Monotonic finite float32 distance, identifying the two signed zeros."""
    if (a & 0x7f800000) == 0x7f800000 or (b & 0x7f800000) == 0x7f800000:
        raise ValueError("ULP distance requires finite float32 values")

    def ordered(bits):
        magnitude = bits & 0x7fffffff
        return -magnitude if bits & 0x80000000 else magnitude

    return abs(ordered(a) - ordered(b))


def regular_input(path):
    path = Path(path).resolve(strict=True)
    # NONBLOCK plus fstat rejects special files without hanging on a FIFO race.
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
    stream = os.fdopen(fd, "rb")
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode):
        stream.close()
        raise ValueError(f"input is not a regular file: {path}")
    return path, stream, info


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def display(value):
    return value if math.isfinite(value) else ("nan" if math.isnan(value) else ("+inf" if value > 0 else "-inf"))


def field_stats(name, tolerance):
    return {"field": name, "absolute_tolerance": tolerance, "values": 0,
            "bitwise_equal_values": 0, "float_equal_values": 0, "different_bytes": 0,
            "finite_pairs": 0, "reference_nonfinite": 0, "candidate_nonfinite": 0,
            "exceeds_tolerance": 0, "max_absolute_difference": 0.0,
            "max_ulp_distance": 0, "sum_squares": 0.0, "sum_correction": 0.0,
            "examples_heap": [], "nonfinite_examples": []}


def compare_files(reference, candidate, tolerances=None, examples=3):
    tolerances = tolerances or dict.fromkeys(set(GROUPS), 0.0)
    for group in set(GROUPS):
        value = tolerances.get(group)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{group} tolerance must be finite and nonnegative")
    if not isinstance(examples, int) or not 0 <= examples <= 20:
        raise ValueError("examples must be 0..20 per field")
    report = {"schema_version": 1, "format": "canonical little-endian float32 N x 8",
              "field_order": list(FIELDS), "units": ["m"] * 3 + ["m/s"] * 3 + ["kg/m^3", "Pa"],
              "comparison_mode": "absolute-tolerance comparison, NOT bitwise acceptance",
              "interpretation": "Only sample values and file structure are compared. A pass is not physical validation, convergence evidence, internal-state equality, or a restart guarantee.",
              "absolute_tolerances": tolerances, "inputs": {}, "fields": {}, "failures": []}
    streams = []
    try:
        for side, requested in [("reference", reference), ("candidate", candidate)]:
            path, stream, info = regular_input(requested)
            streams.append((side, path, stream, info, hashlib.sha256()))
            report["inputs"][side] = {"path": str(path), "bytes": info.st_size,
                                     "particles": info.st_size // RECORD_BYTES if info.st_size % RECORD_BYTES == 0 else None}
            if info.st_size == 0 or info.st_size % RECORD_BYTES:
                report["failures"].append(f"{side}: input must contain a nonempty whole number of 32-byte records")
        if streams[0][3].st_size != streams[1][3].st_size:
            report["failures"].append("sample shapes differ")
        compatible = not report["failures"]
        stats = [field_stats(name, tolerances[group]) for name, group in zip(FIELDS, GROUPS)]
        row = 0
        while True:
            chunks = [entry[2].read(CHUNK_BYTES) for entry in streams]
            for entry, chunk in zip(streams, chunks):
                entry[4].update(chunk)
            if not any(chunks):
                break
            if not compatible:
                continue  # Still hash both complete inputs on shape failure.
            if len(chunks[0]) != len(chunks[1]) or len(chunks[0]) % RECORD_BYTES:
                raise ValueError("input changed length while being read")
            for offset in range(0, len(chunks[0]), RECORD_BYTES):
                a, b = F32_RECORD.unpack_from(chunks[0], offset), F32_RECORD.unpack_from(chunks[1], offset)
                bits_a, bits_b = U32_RECORD.unpack_from(chunks[0], offset), U32_RECORD.unpack_from(chunks[1], offset)
                for index, item in enumerate(stats):
                    left, right, raw_left, raw_right = a[index], b[index], bits_a[index], bits_b[index]
                    item["values"] += 1
                    item["bitwise_equal_values"] += raw_left == raw_right
                    item["float_equal_values"] += left == right
                    item["different_bytes"] += sum(((raw_left >> shift) & 255) != ((raw_right >> shift) & 255) for shift in (0, 8, 16, 24))
                    example = {"particle_index": row, "reference": display(left), "candidate": display(right),
                               "reference_bits": f"{raw_left:08x}", "candidate_bits": f"{raw_right:08x}"}
                    if not math.isfinite(left) or not math.isfinite(right):
                        item["reference_nonfinite"] += not math.isfinite(left)
                        item["candidate_nonfinite"] += not math.isfinite(right)
                        if len(item["nonfinite_examples"]) < examples:
                            item["nonfinite_examples"].append(example)
                        continue
                    item["finite_pairs"] += 1
                    difference = abs(float(left) - float(right))
                    ulps = ulp_distance_bits(raw_left, raw_right)
                    item["exceeds_tolerance"] += difference > item["absolute_tolerance"]
                    item["max_absolute_difference"] = max(item["max_absolute_difference"], difference)
                    item["max_ulp_distance"] = max(item["max_ulp_distance"], ulps)
                    # Compensated sum; float32 difference squares fit in float64.
                    increment = difference * difference - item["sum_correction"]
                    total = item["sum_squares"] + increment
                    item["sum_correction"] = (total - item["sum_squares"]) - increment
                    item["sum_squares"] = total
                    if raw_left != raw_right and examples:
                        example.update(absolute_difference=difference, ulp_distance=ulps)
                        entry = (difference, ulps, row, example)
                        heap = item["examples_heap"]
                        if len(heap) < examples:
                            heapq.heappush(heap, entry)
                        elif entry[:3] > heap[0][:3]:
                            heapq.heapreplace(heap, entry)
                row += 1
        for side, path, stream, initial, digest in streams:
            report["inputs"][side]["sha256"] = digest.hexdigest()
            if identity(os.fstat(stream.fileno())) != identity(initial) or identity(path.stat()) != identity(initial):
                report["failures"].append(f"{side}: source file changed during comparison")
        if compatible:
            report["particles"] = row
            for item in stats:
                count = item["finite_pairs"]
                item["rms_absolute_difference"] = math.sqrt(item.pop("sum_squares") / count) if count else None
                item.pop("sum_correction")
                item["max_difference_examples"] = [entry[3] for entry in sorted(item.pop("examples_heap"), reverse=True)]
                item["bitwise_different_values"] = item["values"] - item["bitwise_equal_values"]
                item["float_different_values"] = item["values"] - item["float_equal_values"]
                item["equal_bytes"] = item["values"] * 4 - item["different_bytes"]
                if not count:
                    item["max_absolute_difference"] = item["max_ulp_distance"] = None
                if item["reference_nonfinite"] or item["candidate_nonfinite"]:
                    report["failures"].append(item["field"] + ": nonfinite samples")
                if item["exceeds_tolerance"]:
                    report["failures"].append(f"{item['field']}: {item['exceeds_tolerance']} values exceed absolute tolerance {item['absolute_tolerance']}")
                report["fields"][item["field"]] = item
            report["totals"] = {key: sum(item[key] for item in stats) for key in (
                "values", "bitwise_equal_values", "bitwise_different_values", "float_equal_values",
                "float_different_values", "different_bytes", "equal_bytes", "exceeds_tolerance")}
        report["bitwise_equal"] = compatible and report["inputs"]["reference"]["sha256"] == report["inputs"]["candidate"]["sha256"]
        report["all_float_values_equal"] = compatible and report["totals"]["float_different_values"] == 0
        report["status"] = "failed" if report["failures"] else "passed"
        return report
    finally:
        for _, _, stream, _, _ in streams:
            stream.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing files are never overwritten")
    parser.add_argument("--examples", type=int, default=3, help="Largest differences per field, 0..20")
    for group in dict.fromkeys(GROUPS):
        parser.add_argument("--" + group + "-atol", type=float, default=0.0)
    args = parser.parse_args(argv)
    tolerances = {group: getattr(args, group + "_atol") for group in set(GROUPS)}
    if any(not math.isfinite(value) or value < 0 for value in tolerances.values()) or not 0 <= args.examples <= 20:
        parser.error("absolute tolerances must be finite and nonnegative; examples must be 0..20")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists; choose a new artifact path")
    try:
        report = compare_files(args.reference, args.candidate, tolerances, args.examples)
    except (OSError, ValueError) as error:
        report = {"schema_version": 1, "status": "failed", "error": str(error),
                  "reference": str(args.reference), "candidate": str(args.candidate)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
