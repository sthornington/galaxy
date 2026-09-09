#!/usr/bin/env python3
"""Live CUDA transport checks against an independent physical-coordinate ODE.

Only the paper-core GET/frame endpoints are accessed. This is a transport and
presentation-quantity check, NOT full corrected NS or a Mac frame-rate claim.
Run while owning /tmp/galaxy-science-validation.lock.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from paper_render_profile import decode_table, sample_table


def seed(cohort, index):
    f = ((index+.5)*.7548776662466927) % 1
    e = ((index+.5)*.5698402909980532) % 1
    theta = 2*math.pi*(((index+.5)*.6180339887498948) % 1)
    return .5+3.3*f, -.011110958707468775+(1 if (index+cohort) % 2 else -1)*(.004+.028*e), theta


class Reference:
    def __init__(self, data):
        self.table, self.p = decode_table(data)
        self.h = self.p["h"]
        self.A, self.D = .5+self.h, .5-self.h

    def fields(self, Y, eta):
        return sample_table(self.table, Y, eta, y_max=self.p["y_max"],
                            eta_min=self.p["eta_min"], eta_max=self.p["eta_max"])

    def material(self, age, R, Z):
        # Independent inversion of physical coordinates in the birth frame.
        tau = math.exp(-age)
        if Z == 0:
            q = tau
        else:
            lo = max(tau, abs(Z)**(1/self.D))
            hi = lo*2**(1/(1-2*self.h))
            q = brentq(lambda q: tau/q+Z*Z*q**(2*self.h-1)-1,
                       lo, hi, xtol=5e-15, rtol=1e-14)
        return R*R/(2*q), Z/q**self.D, q

    def world_rhs(self, age, state):
        R, Z = state
        Y, eta, q = self.material(age, R, Z)
        U, avg, avg_eta, _ = self.fields(Y, eta)
        d, L = 1-eta*eta, 1-2*self.h*eta*eta
        v0 = (2*eta*U-2*self.D*eta*avg-d*avg_eta)/L
        return (math.exp(-age)*v0*R/(2*q), math.exp(-age)*q**(-self.A)*U)

    def integrate(self, cohort, index, ages):
        Y, eta, theta = seed(cohort, index)
        d = 1-eta*eta
        initial = [math.sqrt(2*Y/d), eta*d**(-self.D)]
        result = solve_ivp(self.world_rhs, (0, max(ages)), initial, method="DOP853",
                           t_eval=ages, rtol=2e-11, atol=2e-12, max_step=1/128) if max(ages) else None
        if result is not None and not result.success:
            raise AssertionError(result.message)
        return np.asarray(initial)[:, None] if result is None else result.y

    def expected_record(self, cohort, index, age, current_s, physical):
        birth = cohort*.25
        sample_s = birth+age
        Y, eta, qhat = self.material(age, *physical)
        _, _, theta = seed(cohort, index)
        current_radius = physical[0]*math.exp(.5*(current_s-birth))
        xyz = [current_radius*math.cos(theta), current_radius*math.sin(theta),
               physical[1]*math.exp(self.D*(current_s-birth))]
        U, avg, avg_eta, pi = self.fields(Y, eta)
        d, L = 1-eta*eta, 1-2*self.h*eta*eta
        v0 = (2*eta*U-2*self.D*eta*avg-d*avg_eta)/L
        ur = v0*math.sqrt(2*Y*d/self.p["Lambda"])/2*math.exp(sample_s/2)
        uz = U*d**self.A*math.exp(self.A*sample_s)
        logp = (2*self.p["log_pstar"]+math.log(-pi)+2*self.A*(sample_s+math.log(d)))/math.log(10)
        return np.array([*xyz, math.log10(math.hypot(ur, uz)), U*d**self.A, logp, age, 1.])


def decode(data, request):
    assert len(data) >= 8 and data[:4] == b"PCF1"
    length, = struct.unpack_from("<I", data, 4)
    assert 0 < length <= 2*1024*1024 and length % 4 == 0
    header = json.loads(data[8:8+length])
    assert header["model"] == "paper_inner_core" and header["backend"] == "cuda"
    assert header["full_corrected_ns"] is False and header["theorem_qualified"] is False
    assert header["s"] == request["s"] and header["requested_count"] == request["count"]
    assert header["vertices_per_line"] == request["vertices_per_line"]
    newest = math.floor(request["s"]*4)
    first = max(0, newest-7)
    ids = [cohort*1024+index for cohort in range(first, newest+1) for index in range(request["count"]//8)]
    assert header["ids"] == ids
    assert header["paths"] == len(ids)
    assert math.isclose(header["radial_scale"], math.exp(-request["s"]/2)/math.sqrt(header["Lambda"]), rel_tol=1e-12)
    assert math.isclose(header["axis_eulerian_uz"], header["j0"]*math.exp((.5+header["h"])*request["s"]), rel_tol=1e-12)
    records = np.frombuffer(data, dtype="<f4", offset=8+length)
    assert len(records) == len(ids)*request["vertices_per_line"]*8
    records = records.reshape(len(ids), request["vertices_per_line"], 8)
    assert np.all(np.isfinite(records)) and np.all((records[:, :, 7] == 0) | (records[:, :, 7] == 1))
    assert np.count_nonzero(records[:, :, 7]) == header["valid_vertices"]
    assert np.all(np.diff(records[:, :, 7], axis=1) <= 0), "An exited tracer reappeared"
    return header, records


def run(base, table_path, report=None):
    data = Path(table_path).read_bytes()
    reference = Reference(data)
    report = {} if report is None else report
    report.update(passed=False, scope="CUDA meridional transport and sampled quantities only",
                  full_corrected_ns=False, requests=[], cases=[], material_motion=[])
    def request(path, body=None):
        assert path in ("/api/singularity/paper", "/api/singularity/paper/frame")
        begin = time.perf_counter()
        req = Request(base.rstrip("/")+path, data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=20) as response:
                payload = response.read(16*1024*1024+1)
                status = response.status
        except HTTPError as error:
            status, payload = error.code, error.read(4096)
        elapsed = 1000*(time.perf_counter()-begin)
        assert len(payload) <= 16*1024*1024
        report["requests"].append(dict(path=path, status=status, rtt_ms=elapsed, bytes=len(payload)))
        return status, payload, elapsed
    status, payload, _ = request("/api/singularity/paper")
    assert status == 200
    info = json.loads(payload)
    assert info["table"]["binary_sha256"] == hashlib.sha256(data).hexdigest()
    assert info["qualification"]["transport_export_pass"] is True
    report["source_sha256"] = info["table"]["binary_sha256"]
    def frame(s, count=2048, vertices=24):
        body = dict(s=s, count=count, vertices_per_line=vertices)
        status, payload, elapsed = request("/api/singularity/paper/frame", body)
        assert status == 200, (status, payload[:500])
        header, records = decode(payload, body)
        return header, records, payload, elapsed
    for s, count, vertices in ((0, 256, 16), (.45, 2048, 24), (2.1, 2048, 24), (20.1, 4096, 32), (80, 8192, 48)):
        header, records, payload, elapsed = frame(s, count, vertices)
        max_xyz = max_quantities = 0.
        checked = 0
        # Probe recent cohorts that have not approached the exit boundary; test
        # early, middle and final historical samples at each independently solved age.
        candidates = [i for i in range(header["paths"]) if s-header["birth_s"][i] <= .5 and records[i, -1, 7] == 1]
        for line in [candidates[i] for i in sorted({0, len(candidates)//3, 2*len(candidates)//3, len(candidates)-1})]:
            cohort, index = divmod(header["ids"][line], 1024)
            birth, start = header["birth_s"][line], header["trail_start_s"][line]
            slots = sorted({0, vertices//2, vertices-1})
            ages = sorted(set(start+(s-start)*j/(vertices-1)-birth for j in slots))
            physical = reference.integrate(cohort, index, ages)
            for j in slots:
                age = start+(s-start)*j/(vertices-1)-birth
                expected = reference.expected_record(cohort, index, age, s, physical[:, ages.index(age)])
                actual = records[line, j]
                max_xyz = max(max_xyz, float(np.max(abs(actual[:3]-expected[:3]))))
                max_quantities = max(max_quantities, float(np.max(abs(actual[3:7]-expected[3:7]))))
                checked += 1
        assert max_xyz < 2e-5, max_xyz
        assert max_quantities < 5e-6, max_quantities
        report["cases"].append(dict(s=s, count=count, vertices=vertices, checked=checked,
                                   max_xyz_error=max_xyz, max_quantity_error=max_quantities,
                                   compute_ms=header["compute_ms"], rtt_ms=elapsed, bytes=len(payload)))
    a, ar, _, _ = frame(.1)
    b, br, _, _ = frame(.4)
    lookup = {identity: i for i, identity in enumerate(b["ids"])}
    for i in range(min(32, len(a["ids"]))):
        j = lookup[a["ids"][i]]
        if ar[i, -1, 7] != 1 or br[j, -1, 7] != 1:
            continue
        pa, pb = ar[i, -1, :3].astype(float), br[j, -1, :3].astype(float)
        ra = math.hypot(*pa[:2])*a["radial_scale"]
        rb = math.hypot(*pb[:2])*b["radial_scale"]
        za, zb = pa[2]*a["axial_scale"], pb[2]*b["axial_scale"]
        assert rb < ra, "Material radius did not contract"
        assert abs(zb-za) > 1e-5, "Material particle did not move axially"
        # Changes in a core-following frame must also be nonzero: no uniform-scale-only animation.
        assert np.linalg.norm(pb-pa) > .01
        report["material_motion"].append(dict(id=a["ids"][i], radial_ratio=rb/ra, axial_displacement=zb-za,
                                               core_frame_displacement=float(np.linalg.norm(pb-pa))))
    assert report["material_motion"]
    a, ar, ap, _ = frame(2.1, 2048, 24)
    b, br, _, _ = frame(2.1, 2048, 48)
    np.testing.assert_array_equal(ar[:, -1], br[:, -1])
    frame(80, 256, 16)
    _, _, replay, _ = frame(2.1, 2048, 24)
    # Metadata contains nondeterministic timings; payload alone must be identical.
    def payload_only(packet): return packet[8+struct.unpack_from("<I", packet, 4)[0]:]
    assert payload_only(ap) == payload_only(replay)
    report["deterministic_heads_and_scrubbing"] = True
    for body in ({"s": -1}, {"s": 81}, {"s": 0, "count": 257}, {"s": 0, "count": 8193},
                 {"s": 0, "vertices_per_line": 49}, {"s": 0, "unknown": 1}):
        assert 400 <= request("/api/singularity/paper/frame", body)[0] < 500
    timings = [frame(4.1, 2048, 24) for _ in range(12)]
    report["performance"] = {key: {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}
                              for key, values in (("compute_ms", [r[0]["compute_ms"] for r in timings]),
                                                  ("rtt_ms", [r[3] for r in timings]))}
    report["passed"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18082")
    parser.add_argument("--table", type=Path, default=Path("crates/sim-server/static/singularity/paper-profile.bin"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        report = dict(passed=False)
        try:
            run(args.base_url, args.table, report)
        except Exception as error:
            report["failure"] = repr(error)
            raise
        finally:
            stream.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"passed": report["passed"], "performance": report["performance"]}))


if __name__ == "__main__":
    main()
