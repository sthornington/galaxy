#!/usr/bin/env python3
"""Validate the isolated prescribed-core API; never access physics sessions.

Standard library only. The timing section measures sequential HTTP service
latency and owner-reported evaluation time, NOT simulation or rendering FPS.
Run only while owning the project's exclusive science-validation lock.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time
import traceback
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


H = 0.005
MAX_SAMPLES = 131_072
MAX_RESPONSE = 6 * 1024 * 1024
ALLOWED_PATHS = {"/api/singularity/info", "/api/singularity/frame"}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def norm(values):
    return math.sqrt(math.fsum(x*x for x in values))


def expected_scales(s):
    tau = math.exp(-s)
    lr = math.exp(-0.5*s)
    lz = math.exp(-(0.5-H)*s)
    amplitude = math.exp((0.5+H)*s)
    # Algebraically integrated Gaussian whole-space energy at density one.
    energy = math.pi**1.5 * math.exp((-0.5+3*H)*s) * (5/8 + 3/32*math.exp(-2*H*s))
    return {"tau": tau, "lr": lr, "lz": lz, "velocity_scale": amplitude,
            "omega_scale": amplitude/lr, "kinetic_energy": energy}


def expected_sample(position, s):
    """Independent axis-safe Cartesian Gaussian formulas; no native import."""
    x, y, z = position
    q = math.exp(-H*s)
    r2 = x*x+y*y
    e = math.exp(-0.5*(r2+z*z))
    u = (e*(-0.5*q*x*(1-z*z)-y),
         e*(-0.5*q*y*(1-z*z)+x), e*z*(1-0.5*r2))
    b = 2-0.5*r2+0.5*q*q*(3-z*z)
    omega = (e*z*(q*x-b*y), e*z*(q*y+b*x), e*(2-r2))
    rescaled = (u[0], u[1], q*u[2])
    length = norm(rescaled)
    tangent = tuple(v/length for v in rescaled) if length else (0.0, 0.0, 0.0)
    return norm(u), norm(omega), tangent


def decode_and_validate(data, requested):
    require(len(data) >= 8 and data[:4] == b"SGX1", "missing SGX1 packet magic")
    length = struct.unpack_from("<I", data, 4)[0]
    require(0 < length <= 1_048_576 and length % 4 == 0, "invalid aligned JSON header length")
    require(8+length <= len(data), "truncated SGX1 header")
    metadata = json.loads(data[8:8+length])
    require(isinstance(metadata, dict), "SGX1 metadata must be an object")
    lines = requested.get("lines", 256)
    vertices = requested.get("vertices_per_line", 128)
    s = requested["s"]
    require(metadata.get("version") == 1 and metadata.get("backend") == "cuda"
            and metadata.get("model") == "gaussian_core_illustration", "incorrect backend/model provenance")
    require(metadata.get("lines") == lines and metadata.get("vertices_per_line") == vertices,
            "packet dimensions differ from request")
    require(metadata.get("s") == s and metadata.get("h") == H and metadata.get("unit_density") == 1,
            "incorrect prescribed model parameters")
    require(metadata.get("rescaled_bounds") == [-3.5, -3.5, -3.5, 3.5, 3.5, 3.5],
            "incorrect rescaled bounds")
    limitations = " ".join(metadata.get("limitations", []))
    require("not the paper's solution" in limitations and "instantaneous streamlines" in limitations
            and "No pressure field" in limitations, "missing essential illustration limitations")
    require(isinstance(metadata.get("timing_scope"), str) and "excludes" in metadata["timing_scope"],
            "missing compute timing scope")
    for key in ("s", "tau", "lr", "lz", "velocity_scale", "omega_scale", "kinetic_energy",
                "max_speed", "max_vorticity", "compute_ms"):
        require(finite_number(metadata.get(key)) and metadata[key] >= 0, f"invalid numeric metadata {key}")
    for key, expected in expected_scales(s).items():
        require(math.isclose(metadata[key], expected, rel_tol=2e-12, abs_tol=1e-15),
                f"incorrect analytic {key}: {metadata[key]} versus {expected}")
    require(isinstance(metadata.get("truncated_lines"), int)
            and 0 <= metadata["truncated_lines"] <= lines, "invalid truncated-line count")
    payload = data[8+length:]
    count = lines*vertices
    require(count <= MAX_SAMPLES and len(payload) == count*32, "incorrect SGX1 payload size")
    chosen = {i*(count-1)//99 for i in range(100)}
    maximum_speed = maximum_omega = 0.0
    errors = {"speed_normalized": 0.0, "vorticity_normalized": 0.0,
              "tangent_component": 0.0, "tangent_norm": 0.0}
    for index, record in enumerate(struct.iter_unpack("<8f", payload)):
        require(all(math.isfinite(v) for v in record), f"nonfinite record {index}")
        require(all(abs(v) <= 3.5 for v in record[:3]), f"out-of-bounds point {index}")
        require(record[6] >= 0 and record[7] >= 0, f"negative magnitude {index}")
        tangent_length = norm(record[3:6])
        if tangent_length == 0:
            require(record[6] <= 1e-12, f"zero tangent for nonzero velocity at {index}")
        else:
            errors["tangent_norm"] = max(errors["tangent_norm"], abs(tangent_length-1))
            require(abs(tangent_length-1) <= 2e-6, f"nonunit tangent at {index}")
        maximum_speed = max(maximum_speed, record[6])
        maximum_omega = max(maximum_omega, record[7])
        if index in chosen:
            speed, omega, tangent = expected_sample(record[:3], s)
            errors["speed_normalized"] = max(errors["speed_normalized"], abs(speed-record[6]))
            errors["vorticity_normalized"] = max(errors["vorticity_normalized"], abs(omega-record[7]))
            errors["tangent_component"] = max(errors["tangent_component"],
                                                max(abs(a-b) for a, b in zip(tangent, record[3:6])))
    for key, error in errors.items():
        require(error <= 2e-6, f"independent sample check failed: {key}={error}")
    require(math.isclose(maximum_speed, metadata["max_speed"]/metadata["velocity_scale"],
                         rel_tol=2e-7, abs_tol=1e-12), "sampled speed maximum mismatch")
    require(math.isclose(maximum_omega, metadata["max_vorticity"]/metadata["omega_scale"],
                         rel_tol=2e-7, abs_tol=1e-12), "sampled vorticity maximum mismatch")
    summary = {"request": requested, "records": count, "bytes": len(data),
               "payload_sha256": hashlib.sha256(payload).hexdigest(),
               "metadata": metadata, "independent_sample_checks": len(chosen), "max_errors": errors}
    return summary, payload


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


class Client:
    def __init__(self, base_url):
        if "://" not in base_url:
            base_url = "http://"+base_url
        parsed = urlsplit(base_url)
        require(parsed.scheme in ("http", "https") and parsed.hostname
                and not parsed.username and not parsed.password and parsed.path in ("", "/")
                and not parsed.query and not parsed.fragment, "base URL must be a plain HTTP(S) origin")
        self.origin = base_url.rstrip("/")
        self.requests = []
        self.opener = build_opener(NoRedirect())

    def request(self, path, body=None):
        require(path in ALLOWED_PATHS, "validator may access only the isolated singularity API")
        method = "GET" if body is None else "POST"
        encoded = body if isinstance(body, bytes) else (json.dumps(body, allow_nan=False).encode() if body is not None else None)
        request = Request(self.origin+path, data=encoded, method=method,
                          headers={"Content-Type": "application/json", "Accept": "application/octet-stream, application/json"})
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=20) as response:
                status, content_type = response.status, response.headers.get("Content-Type", "")
                data = response.read(MAX_RESPONSE+1)
        except HTTPError as error:
            status, content_type = error.code, error.headers.get("Content-Type", "")
            data = error.read(MAX_RESPONSE+1)
            error.close()
        elapsed = 1000*(time.perf_counter()-started)
        require(len(data) <= MAX_RESPONSE, "response exceeds bounded validator buffer")
        self.requests.append({"method": method, "path": path, "status": status,
                              "rtt_ms": elapsed, "bytes": len(data)})
        return status, content_type, data, elapsed

    def frame(self, request):
        status, content_type, data, elapsed = self.request("/api/singularity/frame", request)
        require(status == 200, f"frame returned HTTP {status}: {data[:512]!r}")
        require(content_type.startswith("application/octet-stream"), "frame has incorrect content type")
        summary, payload = decode_and_validate(data, request)
        summary["rtt_ms"] = elapsed
        return summary, payload


def percentile(values, fraction):
    ordered = sorted(values)
    point = (len(ordered)-1)*fraction
    lower = math.floor(point)
    upper = math.ceil(point)
    return ordered[lower]+(ordered[upper]-ordered[lower])*(point-lower)


def run(client, report):
    status, content_type, data, _ = client.request("/api/singularity/info")
    require(status == 200 and content_type.startswith("application/json"), "info request failed")
    info = json.loads(data)
    require(info.get("model") == "gaussian_core_illustration" and info.get("backend") == "cuda"
            and info.get("mode") == "prescribed_scaling_illustration", "incorrect info model")
    require(info.get("s_range") == [0, 12] and info.get("max_samples") == MAX_SAMPLES
            and info.get("h") == H, "incorrect info bounds")
    require(math.isclose(info["initial_energy"], expected_scales(0)["kinetic_energy"], rel_tol=2e-12),
            "incorrect initial whole-space energy")
    report["info"] = info
    reference = None
    default_states = []
    for s in (0, 6, 12):
        for lines, vertices in ((8, 16), (256, 128), (512, 256)):
            request = {"s": s, "lines": lines, "vertices_per_line": vertices}
            summary, payload = client.frame(request)
            report["cases"].append(summary)
            if lines == 256:
                default_states.append(summary["metadata"])
                if s == 6:
                    reference = payload
    require(all(a["kinetic_energy"] > b["kinetic_energy"]
                and a["velocity_scale"] < b["velocity_scale"]
                and a["omega_scale"] < b["omega_scale"]
                for a, b in zip(default_states, default_states[1:])), "incorrect shrink/intensification trends")

    invalid = [{"s": -0.01}, {"s": 12.01}, {"s": None}, {"s": "6"},
               {"s": 0, "lines": 7}, {"s": 0, "lines": 1025},
               {"s": 0, "vertices_per_line": 15}, {"s": 0, "vertices_per_line": 257},
               {"s": 0, "lines": 1024, "vertices_per_line": 256},
               {"s": 0, "lines": -1}, {"s": 0, "unknown": 1},
               b'{"s":NaN}', b'{"s":Infinity}', b'{"s":1e309}']
    for body in invalid:
        status, _, data, elapsed = client.request("/api/singularity/frame", body)
        require(400 <= status < 500, f"invalid input not rejected by client-error status: {body!r}: {status}")
        report["invalid_requests"].append({"input": body.decode() if isinstance(body, bytes) else body,
                                           "status": status, "rtt_ms": elapsed, "response": data[:512].decode(errors="replace")})
    seek, payload = client.frame({"s": 6})
    require(payload == reference, "seek replay changed deterministic record bytes")
    report["seek_replay"] = {"passed": True, "records_sha256": seek["payload_sha256"],
                              "comparison": "s=6 records before and after s=12 and rejected requests; timing header excluded"}
    # Explicit warmup excluded; this also tests defaults in the request schema.
    warmup, payload = client.frame({"s": 6})
    require(payload == reference, "default frame differs from explicitly requested budget")
    report["timing_warmup"] = {"compute_ms": warmup["metadata"]["compute_ms"], "rtt_ms": warmup["rtt_ms"]}
    measurements = []
    for _ in range(20):
        summary, payload = client.frame({"s": 6})
        require(payload == reference, "repeated warmed request changed record bytes")
        measurements.append({"compute_ms": summary["metadata"]["compute_ms"],
                             "rtt_ms": summary["rtt_ms"], "bytes": summary["bytes"]})
    report["timing"] = {"scope": "20 sequential warmed default prescribed-field requests; not simulation FPS or browser/render FPS",
                         "owner_compute_scope": warmup["metadata"]["timing_scope"],
                         "rtt_scope": "HTTP request through complete response body, excluding Python decoding/formula checks",
                         "percentile_method": "linear interpolation at (n-1)*p", "measurements": measurements}
    for key in ("compute_ms", "rtt_ms", "bytes"):
        values = [item[key] for item in measurements]
        report["timing"][key] = {"min": min(values), "p50": percentile(values, .5),
                                  "p95": percentile(values, .95), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18082")
    parser.add_argument("--output", type=Path, help="optional JSON report file; failures are persisted too")
    args = parser.parse_args()
    report = {"schema_version": 1, "passed": False,
              "model_scope": "Prescribed Gaussian divergence-free illustration; not the paper's solution, a Navier--Stokes evolution, or a proof of blowup",
              "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "base_url": args.base_url, "cases": [], "invalid_requests": []}
    client = None
    try:
        client = Client(args.base_url)
        run(client, report)
        report["passed"] = True
    except Exception as error:
        report["failure"] = str(error)
        report["traceback"] = traceback.format_exc()
    finally:
        if client is not None:
            report["requests"] = client.requests
        encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
        sys.stdout.write(encoded)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
