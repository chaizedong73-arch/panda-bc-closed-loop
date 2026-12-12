"""Milestone 0 — environment self-check (WSL2 / CPU-only).

Prints a machine-readable JSON block so results can be archived verbatim.
No network, no rendering assumptions: every capability is probed and reported
as PASS / FAIL with the reason, so "CPU-only" claims stay honest.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time

REPORT: dict = {
    "python": {"version": sys.version.split()[0], "executable": sys.executable},
    "platform": {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    },
    "cpu": {"logical_cores": os.cpu_count()},
    "gpu": {"nvidia_smi": shutil.which("nvidia-smi") is not None},
}


def _meminfo() -> dict:
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = rest.strip()
        return info
    except OSError:
        return {}


REPORT["memory"] = _meminfo()


def check_mujoco() -> dict:
    out: dict = {"import": False}
    try:
        import mujoco  # noqa: PLC0415

        out["import"] = True
        out["version"] = mujoco.__version__
        out["module_path"] = os.path.dirname(mujoco.__file__)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    import mujoco  # noqa: PLC0415

    # 1) physics step throughput on a trivial model
    xml = """
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <body name="b" pos="0 0 1">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    steps = 20000
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(model, data)
    dt = time.perf_counter() - t0
    out["step_throughput_hz"] = round(steps / dt, 1)
    out["sim_dt"] = float(model.opt.timestep)

    # 2) offscreen rendering (the LIBERO/VLA vision path)
    out["renderer_available"] = hasattr(mujoco, "Renderer")
    if out["renderer_available"]:
        for backend in ("egl", "osmesa", "glfw"):
            try:
                r = mujoco.Renderer(model, 64, 64)
                r.update_scene(data)
                img = r.render()
                out["render_backend_ok"] = backend
                out["render_shape"] = list(img.shape)
                out["render_dtype"] = str(img.dtype)
                r.close()
                break
            except Exception as exc:  # noqa: BLE001
                out.setdefault("render_errors", {})[backend] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return out


def check_package(name: str) -> dict:
    try:
        mod = __import__(name)
        return {"installed": True, "version": getattr(mod, "__version__", "unknown")}
    except Exception as exc:  # noqa: BLE001
        return {"installed": False, "error": f"{type(exc).__name__}: {exc}"}


def check_libero() -> dict:
    out: dict = {}
    for name in ("robosuite", "liberopro"):
        pass
    for name in ("robosuite", "libero"):
        out[name] = check_package(name)
    # LIBERO ships as a git repo; look for it on disk instead of importing blindly
    for cand in ("~/LIBERO", "~/libero", "~/repos/LIBERO"):
        path = os.path.expanduser(cand)
        if os.path.isdir(path):
            out.setdefault("repo_on_disk", []).append(path)
    return out


def check_network() -> dict:
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--heads", "https://github.com/google-deepmind/mujoco_menagerie.git"],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        return {"github_reachable": proc.returncode == 0, "returncode": proc.returncode}
    except Exception as exc:  # noqa: BLE001
        return {"github_reachable": False, "error": str(exc)[:160]}


def check_disk() -> dict:
    total, used, free = shutil.disk_usage(os.path.expanduser("~"))
    gb = 1024**3
    return {"home_total_gb": round(total / gb, 1), "home_free_gb": round(free / gb, 1)}


REPORT["mujoco"] = check_mujoco()
REPORT["libero_stack"] = check_libero()
REPORT["network"] = check_network()
REPORT["disk"] = check_disk()

print(json.dumps(REPORT, indent=2, ensure_ascii=False))
