#!/usr/bin/env python3
"""Real CUDA pathline checks against independently integrated WORLD-coordinate ODEs.

Run under the science-validation lock. No physics session endpoints are used.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import struct
import time


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


root = Path(__file__).resolve().parents[1]
wire = module("singularity_wire", root / "scripts/validate-singularity.py")
reference = module("singularity_reference", root / "tests/test_singularity_model.py")
wire.ALLOWED_PATHS.add("/api/singularity/pathlines")


def world_rhs(s, point):
    # Independent of the CUDA moving-coordinate integrator: dx/ds = exp(-s)u.
    return tuple(math.exp(-s)*v for v in reference.velocity(point, s))


def world_reference(cohort, seed, end):
    birth = cohort*0.25
    initial = reference.world_point(reference.dye_seed(cohort, seed), birth)
    return reference.integrate_pathline(initial, birth, end, max_step=1/1024, rhs=world_rhs)


def decode(data, s, count, vertices):
    wire.require(len(data) >= 8 and data[:4] == b"SGP1", "Wrong or truncated material path packet")
    length = struct.unpack_from("<I", data, 4)[0]
    wire.require(0 < length <= 131072 and length % 4 == 0 and len(data) >= 8+length,
                 "Invalid aligned material path metadata length")
    header = json.loads(data[8:8+length], parse_constant=lambda value:
                        wire.require(False, f"Nonfinite JSON constant: {value}"))
    wire.require(isinstance(header, dict), "Material path metadata must be an object")
    wire.require(type(header.get("version")) is int and header["version"] == 1
                 and header.get("model") == "gaussian_core_illustration"
                 and header.get("backend") == "cuda", "Incorrect pathline model/backend provenance")
    for key in ("s", "tau", "lr", "lz", "velocity_scale", "omega_scale", "kinetic_energy",
                "max_speed", "max_vorticity", "compute_ms", "h", "unit_density"):
        wire.require(wire.finite_number(header.get(key)) and header[key] >= 0,
                     f"Invalid numeric pathline metadata: {key}")
    wire.require(header["h"] == wire.H and header["unit_density"] == 1,
                 "Incorrect pathline model parameters")
    for key in ("requested_count", "vertices_per_line", "lines", "seeds_per_cohort", "truncated_lines"):
        wire.require(type(header.get(key)) is int and header[key] >= 0,
                     f"Invalid integer pathline metadata: {key}")
    wire.require(header["truncated_lines"] == 0, "Material paths must not be truncated")
    wire.require(12 <= count <= 1536 and count % 12 == 0 and 16 <= vertices <= 64,
                 "Invalid requested pathline dimensions")
    for key, expected in (("cohort_interval", 0.25), ("cohort_lifetime", 3),
                          ("trail_window", 0.6), ("integration_step_s", 1/128)):
        wire.require(wire.finite_number(header.get(key)) and header[key] == expected,
                     f"Incorrect pathline integration contract: {key}")
    wire.require(header.get("integration") == "rk4_physical_pathline_log_clock",
                 "Incorrect pathline integrator")
    limitations = header.get("limitations")
    wire.require(isinstance(limitations, list) and all(isinstance(value, str) for value in limitations),
                 "Invalid pathline limitations")
    limitation_text = " ".join(limitations)
    wire.require("not the paper's solution" in limitation_text
                 and "material path histories" in limitation_text
                 and "No pressure field" in limitation_text, "Missing scientific pathline limitations")
    wire.require(isinstance(header.get("timing_scope"), str)
                 and "excludes" in header["timing_scope"], "Missing pathline timing scope")
    assert header["geometry"] == "material_pathlines"
    assert header["quantity_epoch"] == "historical_sample_time" and header["tangent_space"] == "world"
    assert header["s"] == s and header["requested_count"] == count
    assert header["vertices_per_line"] == vertices
    seeds = count//12
    newest = math.floor(s*4)
    first = max(0, newest-11)
    expected_ids = list(range(first*seeds, (newest+1)*seeds))
    wire.require(header["seeds_per_cohort"] == seeds, "Incorrect cohort seed count")
    for key in ("ids", "birth_s", "trail_start_s"):
        wire.require(isinstance(header.get(key), list) and len(header[key]) == len(expected_ids),
                     f"Incorrect pathline metadata array length: {key}")
    wire.require(all(type(identity) is int and identity >= 0 for identity in header["ids"]),
                 "Path identities must be nonnegative integers")
    assert header["ids"] == expected_ids
    assert header["lines"] == len(expected_ids)
    assert header["rescaled_bounds"] == [-32, -32, -32, 32, 32, 32]
    assert header["integration_step_s"] == 1/128
    for key, expected in wire.expected_scales(s).items():
        assert math.isclose(header[key], expected, rel_tol=2e-12), key
    payload = data[8+length:]
    assert len(payload) == header["lines"]*vertices*32
    rows = list(struct.iter_unpack("<8f", payload))
    for row in rows:
        assert all(math.isfinite(x) for x in row)
        assert max(abs(x) for x in row[:3]) <= 32
        assert abs(math.hypot(*row[3:6])-1) < 2e-6
        assert row[6] >= 0 and row[7] >= 0
    for component, maximum, scale in ((6, "max_speed", "velocity_scale"),
                                       (7, "max_vorticity", "omega_scale")):
        wire.require(math.isclose(max(row[component] for row in rows), header[maximum]/header[scale],
                                  rel_tol=2e-7, abs_tol=1e-12), f"Sampled pathline {maximum} mismatch")
    for i, identity in enumerate(expected_ids):
        birth = (identity//seeds)*0.25
        wire.require(wire.finite_number(header["birth_s"][i])
                     and wire.finite_number(header["trail_start_s"][i])
                     and 0 <= header["birth_s"][i] <= header["trail_start_s"][i] <= s
                     and s-header["birth_s"][i] < 3, "Invalid active pathline birth/history interval")
        assert header["birth_s"][i] == birth
        assert math.isclose(header["trail_start_s"][i], max(birth,s-0.6), abs_tol=1e-12)
    return header, rows, payload


def run(client, report):
    def frame(s, count=384, vertices=32):
        status, content_type, data, rtt = client.request("/api/singularity/pathlines", {"s":s,"count":count,"vertices_per_line":vertices})
        assert status == 200, (status,data[:512])
        assert content_type.startswith("application/octet-stream")
        header, rows, payload = decode(data,s,count,vertices)
        return header,rows,payload,rtt

    for s, count, vertices in [(0,384,32),(0.45,96,32),(2.9,384,32),(6.1,384,32),(12,1536,64)]:
        header,rows,payload,rtt = frame(s,count,vertices)
        max_position_error = max_speed_error = max_curl_error = 0
        checked = 0
        line_indices = sorted({0,header["lines"]//3,header["lines"]//2,header["lines"]-1})
        for i in line_indices:
            identity = header["ids"][i]
            cohort, seed = divmod(identity,count//12)
            start = header["trail_start_s"][i]
            for j in [0,vertices//2,vertices-1]:
                sample_time = start+(s-start)*j/(vertices-1)
                expected_world = world_reference(cohort,seed,sample_time)
                row = rows[i*vertices+j]
                actual_world = (row[0]*header["lr"],row[1]*header["lr"],row[2]*header["lz"])
                error = max(abs(a-b)/scale for a,b,scale in zip(actual_world,expected_world,[header["lr"],header["lr"],header["lz"]]))
                max_position_error = max(max_position_error,error)
                speed = math.hypot(*reference.velocity(expected_world,sample_time))/header["velocity_scale"]
                curl = math.hypot(*reference.vorticity(expected_world,sample_time))/header["omega_scale"]
                max_speed_error = max(max_speed_error,abs(speed-row[6]))
                max_curl_error = max(max_curl_error,abs(curl-row[7]))
                checked += 1
        assert max_position_error < 3e-6, max_position_error
        assert max_speed_error < 3e-6, max_speed_error
        assert max_curl_error < 3e-6, max_curl_error
        report["cases"].append({"s":s,"requested_count":count,"active":header["lines"],
            "vertices":vertices,"reference_samples":checked,"max_position_error_rescaled":max_position_error,
            "max_speed_error_normalized":max_speed_error,"max_curl_error_normalized":max_curl_error,
            "compute_ms":header["compute_ms"],"rtt_ms":rtt,"bytes":len(payload)})

    old,old_rows,_,_ = frame(0)
    new,new_rows,_,_ = frame(0.4)
    changes = []
    for identity in old["ids"]:
        oi = old["ids"].index(identity)*32+31
        ni = new["ids"].index(identity)*32+31
        a = [old_rows[oi][axis]*[old["lr"],old["lr"],old["lz"]][axis] for axis in range(3)]
        b = [new_rows[ni][axis]*[new["lr"],new["lr"],new["lz"]][axis] for axis in range(3)]
        radial = math.hypot(*b[:2])/math.hypot(*a[:2])
        axial = abs(b[2])/abs(a[2])
        angle = math.atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1])
        assert radial < 1 and axial > 1 and angle > 0, (identity,radial,axial,angle)
        changes.append({"id":identity,"radius_ratio":radial,"axial_ratio":axial,"rotation_radians":angle})
    report["material_motion"] = changes
    a,ra,pa,_ = frame(6.1,384,32)
    b,rb,pb,_ = frame(6.1,384,64)
    assert a["ids"] == b["ids"]
    assert all(ra[i*32+31] == rb[i*64+63] for i in range(a["lines"])), "Head position depends on trail resolution"
    frame(12)
    _,_,repeat,_ = frame(6.1,384,32)
    assert repeat == pa, "Scrub replay changes material identities/paths"
    report["deterministic_replay_and_head_resolution"] = True
    for body in [{"s":-1},{"s":13},{"s":0,"count":13},{"s":0,"count":1548},
                 {"s":0,"vertices_per_line":65},{"s":0,"unknown":1}]:
        assert 400 <= client.request("/api/singularity/pathlines",body)[0] < 500
    measurements = []
    frame(6)
    for _ in range(20):
        metadata,_,_,rtt = frame(6)
        measurements.append({"compute_ms":metadata["compute_ms"],"rtt_ms":rtt})
    report["timing"] = {key:{"p50":wire.percentile([row[key] for row in measurements],.5),
        "p95":wire.percentile([row[key] for row in measurements],.95)} for key in ["compute_ms","rtt_ms"]}
    report["passed"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18082")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    # Reserve before constructing the client or requesting GPU work. Never
    # overwrite previous evidence, including an incomplete earlier run.
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        report = {"passed":False,"status":"running","cases":[],
                  "scope":"Material paths in prescribed field; not independent NS or Mac FPS"}
        output.write(json.dumps(report,indent=2,allow_nan=False)+"\n")
        output.flush()
        try:
            client = wire.Client(args.base_url)
            run(client,report)
        except BaseException as error:
            report["passed"] = False
            report["failure"] = repr(error)
            raise
        finally:
            report["status"] = "complete" if report["passed"] else "failed"
            output.seek(0)
            output.write(json.dumps(report,indent=2,allow_nan=False)+"\n")
            output.truncate()
            output.flush()
            print(json.dumps({"passed":report["passed"],"timing":report.get("timing"),
                "failure":report.get("failure"),"output":str(args.output)},allow_nan=False))
