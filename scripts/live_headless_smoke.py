#!/usr/bin/env python3
import argparse
import asyncio
import hashlib
import json
import os
import struct
from copy import deepcopy

import aiohttp
import websockets


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exercise the live sim-server stack without opening a browser."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:18081",
        help="HTTP base URL for a disposable test server (default port 18081)",
    )
    parser.add_argument(
        "--preview-budget",
        type=int,
        default=64,
        help="Preview particle budget for the smoke session",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="Random seed for the smoke session",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    ws_base = base_url.replace("http://", "ws://").replace("https://", "wss://")

    token = os.environ.get("SIM_ACCESS_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with aiohttp.ClientSession(
        headers=headers, timeout=aiohttp.ClientTimeout(total=120)
    ) as session:
        await assert_static_assets(session, base_url)
        preset = await fetch_minor_merger(session, base_url)
        config = shrink_config(
            preset["config"],
            preview_budget=args.preview_budget,
        )
        session_id = await create_session(
            session,
            base_url,
            config=config,
            seed=args.seed,
            preview_budget=args.preview_budget,
        )
        active_ids = {session_id}
        try:
            await wait_until_ready(session, base_url, session_id)
            await step_session(session, base_url, session_id)
            await assert_json_frame(ws_base, session_id, headers)
            await assert_binary_frame(ws_base, session_id, headers)
            saved = await snapshot_session(session, base_url, session_id)
            checkpoint_id = saved["latest_checkpoint_id"]
            artifact = await download_checkpoint(session, base_url, checkpoint_id)
            imported = await import_checkpoint(session, base_url, artifact)
            if imported["source_checkpoint_id"] != checkpoint_id:
                raise RuntimeError("import did not preserve source provenance")
            async with session.get(base_url + "/api/checkpoints") as response:
                history = await response.json()
                if response.status != 200 or imported["id"] not in {
                    checkpoint["id"] for checkpoint in history
                }:
                    raise RuntimeError("import is missing from saved history")
            async with session.post(
                base_url + f"/api/checkpoints/{imported['id']}/resume"
            ) as response:
                resumed = await response.json()
                if response.status != 200:
                    raise RuntimeError(f"checkpoint resume failed: {resumed}")
            active_ids.add(resumed["id"])
            resumed = await wait_until_ready(session, base_url, resumed["id"])
            if (
                resumed["sim_time_myr"] != saved["sim_time_myr"]
                or resumed["particle_count"] != saved["particle_count"]
            ):
                raise RuntimeError("checkpoint resume lost its clock or particle count")
            continued = await step_session(session, base_url, resumed["id"])
            if continued["sim_time_myr"] <= saved["sim_time_myr"]:
                raise RuntimeError("restored simulation did not advance beyond its saved epoch")
            await assert_binary_frame(ws_base, resumed["id"], headers)
        finally:
            errors = []
            for active_id in active_ids:
                try:
                    async with session.post(
                        base_url + f"/api/session/{active_id}/stop"
                    ) as response:
                        if response.status != 200:
                            errors.append(f"{active_id}: {response.status}")
                except Exception as error:
                    errors.append(f"{active_id}: {error}")
            if errors:
                raise RuntimeError(f"failed to stop smoke sessions: {errors}")

    print("live headless smoke: ok")


async def assert_static_assets(session: aiohttp.ClientSession, base_url: str) -> None:
    for path in (
        "/",
        "/fallback.mjs",
        "/viewer/sim_viewer.js",
        "/viewer/sim_viewer_bg.wasm",
    ):
        async with session.get(base_url + path) as response:
            body = await response.read()
            print(f"{path}: {response.status} ({len(body)} bytes)")
            if response.status != 200 or not body:
                raise RuntimeError(f"asset check failed for {path}: {response.status}")


async def fetch_minor_merger(
    session: aiohttp.ClientSession, base_url: str
) -> dict:
    async with session.get(base_url + "/api/presets") as response:
        presets = await response.json()
        if response.status != 200:
            raise RuntimeError(f"/api/presets failed with {response.status}")
    return next(preset for preset in presets if preset["id"] == "minor-merger")


def shrink_config(config: dict, preview_budget: int) -> dict:
    config = deepcopy(config)
    config["name"] = "live-headless-smoke"
    config["preview"]["particle_budget"] = preview_budget
    config["snapshots"]["cadence_steps"] = 0
    config["gravity"]["mesh_resolution"] = [32, 32, 32]
    config["preview"]["target_fps"] = 30
    for galaxy in config["galaxies"]:
        galaxy["halo_particle_count"] = 96
        galaxy["disk_particle_count"] = 48
        galaxy["bulge_particle_count"] = 12
        galaxy["gas_particle_count"] = 24
        galaxy["equilibrium_snapshot"] = None
    return config


async def create_session(
    session: aiohttp.ClientSession,
    base_url: str,
    config: dict,
    seed: int,
    preview_budget: int,
) -> str:
    async with session.post(
        base_url + "/api/session",
        json={
            "config": config,
            "seed": seed,
            "preview_particle_budget": preview_budget,
        },
    ) as response:
        payload = await response.json()
        if response.status != 200:
            raise RuntimeError(f"session creation failed: {payload}")
        print(
            f"session: {payload['id']} ({payload['particle_count']} particles, state={payload['state']})"
        )
        return payload["id"]


async def wait_until_ready(session: aiohttp.ClientSession, base_url: str, session_id: str) -> dict:
    async with asyncio.timeout(60):
        while True:
            async with session.get(base_url + f"/api/session/{session_id}") as response:
                payload = await response.json()
                if response.status != 200:
                    raise RuntimeError(f"session poll failed: {payload}")
            if payload["state"] == "paused":
                return payload
            if payload["state"] != "initializing":
                raise RuntimeError(f"unexpected initial session state: {payload}")
            await asyncio.sleep(0.1)


async def step_session(
    session: aiohttp.ClientSession, base_url: str, session_id: str
) -> dict:
    async with session.post(
        base_url + f"/api/session/{session_id}/step",
        json={"substeps": 2},
    ) as response:
        payload = await response.json()
        if response.status != 200:
            raise RuntimeError(f"step failed: {payload}")
        print(
            f"step: sim_time={payload['sim_time_myr']} preview={payload['diagnostics']['preview_count']}"
        )
        return payload


async def assert_json_frame(ws_base: str, session_id: str, headers: dict) -> None:
    async with websockets.connect(
        ws_base + f"/ws/frames/{session_id}?format=json", additional_headers=headers
    ) as websocket:
        payload = json.loads(await asyncio.wait_for(websocket.recv(), timeout=5))
        if payload["diagnostics"]["preview_count"] <= 0:
            raise RuntimeError("json frame had no preview particles")
        if payload.get("frame_sequence", 0) <= 0:
            raise RuntimeError("json frame has no transport identity")
        print(
            f"json frame: time={payload['sim_time_myr']} particles={len(payload['particles'])}"
        )


async def assert_binary_frame(ws_base: str, session_id: str, headers: dict) -> None:
    async with websockets.connect(
        ws_base + f"/ws/frames/{session_id}", additional_headers=headers
    ) as websocket:
        payload = await asyncio.wait_for(websocket.recv(), timeout=5)
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise RuntimeError("binary frame payload was empty")
        if len(payload) < 152 or payload[:4] != b"GPKT" or struct.unpack_from("<I", payload, 4)[0] != 3:
            raise RuntimeError("binary frame does not use protocol v3")
        count = struct.unpack_from("<I", payload, 16)[0]
        if len(payload) != 152 + 16 * count or struct.unpack_from("<Q", payload, 80)[0] == 0:
            raise RuntimeError("binary frame has invalid size or sequence")
        print(f"binary frame: {len(payload)} bytes")


async def snapshot_session(
    session: aiohttp.ClientSession, base_url: str, session_id: str
) -> dict:
    async with session.post(
        base_url + f"/api/session/{session_id}/snapshot",
        json={},
    ) as response:
        payload = await response.json()
        if response.status != 200:
            raise RuntimeError(f"snapshot failed: {payload}")
        if not payload.get("latest_checkpoint_id") or not payload.get("latest_snapshot"):
            raise RuntimeError("snapshot did not publish both restart and particle exports")
        print(f"checkpoint: {payload['latest_checkpoint_id']}")
        return payload


async def download_checkpoint(
    session: aiohttp.ClientSession, base_url: str, checkpoint_id: str
) -> bytes:
    async with session.get(
        base_url + f"/api/checkpoints/{checkpoint_id}/export"
    ) as response:
        if response.status != 200 or ".galaxy" not in response.headers.get(
            "Content-Disposition", ""
        ):
            raise RuntimeError(f"checkpoint download failed: {response.status}")
        artifact = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            artifact.extend(chunk)
            if len(artifact) > 64 * 1024 * 1024:
                raise RuntimeError("small smoke checkpoint unexpectedly exceeds 64 MiB")
    if len(artifact) < 16 or artifact[:8] != b"GALAXY01":
        raise RuntimeError("checkpoint container header is invalid")
    metadata_length = struct.unpack_from("<Q", artifact, 8)[0]
    metadata = json.loads(artifact[16 : 16 + metadata_length])
    native = artifact[16 + metadata_length :]
    if (
        len(native) != metadata["backend_bytes"]
        or hashlib.sha256(native).hexdigest() != metadata["backend_sha256"]
        or native[:8] != b"GCUDA001"
        or struct.unpack_from("<Q", native, 8)[0] != metadata["particle_count"]
    ):
        raise RuntimeError("checkpoint integrity or native header is invalid")
    print(f"download: {len(artifact)} bytes, SHA-256 verified")
    return bytes(artifact)


async def import_checkpoint(
    session: aiohttp.ClientSession, base_url: str, artifact: bytes
) -> dict:
    async def chunks():
        for offset in range(0, len(artifact), 65536):
            yield artifact[offset : offset + 65536]

    async with session.post(
        base_url + "/api/checkpoints/import",
        data=chunks(),
        headers={"Content-Type": "application/octet-stream"},
    ) as response:
        imported = await response.json()
        if response.status != 200:
            raise RuntimeError(f"checkpoint import failed: {imported}")
        print(f"import: {imported['id']}")
        return imported


if __name__ == "__main__":
    asyncio.run(main())
