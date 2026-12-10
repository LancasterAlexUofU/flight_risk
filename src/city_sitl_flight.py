"""Record a city-1 course using a freshly launched local ArduCopter SITL process."""

import argparse
import gzip
import json
import math
import os
import socket
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pymavlink import mavutil

import test_line_map
from test_city_sitl import city_walls
from test_line_map import _live_scans

# Coordinates are meters north/east of the survey origin in SITL.cpp.
LAT, LON = 51.8752066, 14.6487830
METERS_PER_DEG = 111319.49
LONGITUDE_SCALE = METERS_PER_DEG * math.cos(math.radians(LAT))
GUARDED_SPEED_MPS = 1.0
STOP_SPEED_MPS = 0.1
STOP_HOLD_MS = 3000

# phase, target north/east, speed limit, yaw rate, minimum phase seconds.
# Each waypoint also requires arrival within 0.8 m and a two-second dwell.
COURSES = {
    "west-east": [
        ("start-west", 0, -26, 2, 0, 3),
        ("cross-city", 0, 18, 3, 0, 18),
        ("destination", 0, 18, 2, 0, 3),
    ],
    "west-east-spoof": [
        ("start-west", 0, -26, 2, 0, 3),
        ("cross-city", 0, 18, 3, 0, 18),
    ],
    "west-east-obstacle": [
        ("start-west", 0, -26, 2, 0, 3),
        ("approach-building", 5, -10, 3, 0, 18),
    ],
    "maneuvers": [
        ("initial", 0, 0, 2, 0, 8),
        ("face-wall", 0, 5, 2, 0, 6),
        ("approach-1", 3, 5, 2, 0, 6),
        ("back-away-1", -0.5, 5, 2, 0, 6),
        ("approach-2", 3, 5, 2, 0, 6),
        ("back-away-2", -0.5, 5, 2, 0, 6),
        ("slow-turn", 0, 5, 2, 15, 25),
        ("lap-start", 1, 0, 3, 0, 8),
        ("lap-east", 1, 11, 3, 0, 8),
        ("lap-north", 12, 11, 3, 18, 8),
        ("lap-west", 12, 0, 3, 0, 8),
        ("lap-south", 1, 0, 3, -18, 8),
        ("settle", 0, 0, 2, 0, 14),
    ],
    "inside": [
        ("initial", 0, 0, 2, 0, 12),
        ("spin", 0, 0, 2, 65, 14),
        ("east-slow", 0, 18, 2, 0, 14),
        ("west-turn", 0, -20, 6, -65, 16),
        ("revisit", 0, 0, 5, 60, 12),
        ("north", 20, 0, 6, 0, 14),
        ("south-turn", -20, 0, 7, 68, 18),
        ("north-turn", 20, 0, 7, -68, 18),
        ("back", 0, 0, 5, 60, 12),
        ("spin-back", 0, 0, 2, -65, 14),
        ("settle", 0, 0, 2, 0, 14),
    ],
    "outside": [
        ("initial", -38, 0, 2, 0, 12),
        ("approach", 0, 0, 4, 0, 18),
        ("exit-north", 38, 0, 8, 65, 18),
        ("far", 38, 0, 2, 0, 10),
        ("south-cross", -38, 0, 10, -68, 23),
        ("reenter", 0, 0, 7, 62, 16),
        ("west", 0, -22, 5, 0, 14),
        ("east-cross", 0, 22, 7, 68, 18),
        ("center", 0, 0, 5, -65, 14),
        ("settle", 0, 0, 2, 0, 14),
    ],
}


def simulator_ports(pid):
    """Linux UDP ports belonging to this test's child process."""
    proc = Path("/proc") / str(pid)
    sockets = set()
    for fd in (proc / "fd").iterdir():
        try:
            sockets.add(os.readlink(fd))
        except FileNotFoundError:
            continue
    entries = (proc / "net/udp").read_text().splitlines()[1:]
    ports = set()
    for entry in entries:
        fields = entry.split()
        if f"socket:[{fields[9]}]" in sockets:
            ports.add(int(fields[1].split(":")[1], 16))
    return ports


def capture(folder, pid):
    trim_startup = (folder / "trim-startup").exists()

    # Every installed copy of this simulated LD06 targets port 14600. Restrict
    # only the test reader's socket; a second SITL may be sending there too.
    class SimulatorSocket(socket.socket):
        peer = None

        def recvfrom(self, size):
            while True:
                packet, sender = super().recvfrom(size)
                if (
                    self.peer is None
                    and sender[0] == "127.0.0.1"
                    and sender[1] in simulator_ports(pid)
                ):
                    self.peer = sender
                    self.connect(sender)
                    (folder / "lidar-source.txt").write_text(f"{pid} {sender}\n")
                if sender == self.peer:
                    return packet, sender

    transport = SimpleNamespace(
        AF_INET=socket.AF_INET, SOCK_DGRAM=socket.SOCK_DGRAM, socket=SimulatorSocket
    )
    with (
        gzip.open(folder / "scans.jsonl.gz", "xt", compresslevel=1) as out,
        (folder / "phases.txt").open("x") as labels,
        patch.object(test_line_map, "socket", transport),
        closing(_live_scans("horizontal")) as scans,
    ):
        moving = False
        for angles, ranges, pose, speed, rate in scans:
            phase = (folder / "phase").read_text().strip()
            if phase == "done":
                return
            if not (folder / "receiving").exists():
                (folder / "receiving").touch()
            target_file = folder / "guard-target.json"
            if target_file.exists() and not (folder / "brake.json").exists():
                target = np.asarray(json.loads(target_file.read_text()))
                delta = target - pose.translation[:2]
                distance = np.linalg.norm(delta)
                if distance > 0.8:
                    sensor_points = ranges[:, None] * np.column_stack(
                        (np.cos(angles), np.sin(angles))
                    )
                    points = sensor_points @ pose.rotation.as_matrix()[:2, :2].T
                    direction = delta / distance
                    along = points @ direction
                    across = points @ np.array([-direction[1], direction[0]])
                    hits = (
                        (along > 0)
                        & (along <= min(4.0, distance))
                        & (abs(across) <= 0.8)
                    )
                    if np.any(hits):
                        event = {
                            "obstacle_ahead_m": float(min(along[hits])),
                            "scan_speed_mps": speed,
                            "position_ne_m": pose.translation[:2].tolist(),
                            "direction_ne": direction.tolist(),
                        }
                        temp = folder / "brake.tmp"
                        temp.write_text(json.dumps(event))
                        temp.replace(folder / "brake.json")
            if trim_startup and not moving:
                moving = phase != "startup" and speed >= 0.25
                if not moving:
                    continue
            out.write(
                json.dumps(
                    [
                        angles.tolist(),
                        ranges.tolist(),
                        pose.as_matrix().tolist(),
                        speed,
                        rate,
                    ]
                )
                + "\n"
            )
            labels.write(phase + "\n")


def set_phase(folder, name):
    temp = folder / "next-phase"
    temp.write_text(name)
    temp.replace(folder / "phase")


def command(link, cmd, *args):
    params = [*args, *([0] * (7 - len(args)))]
    link.mav.command_long_send(
        link.target_system, link.target_component, cmd, 0, *params
    )


def position(link):
    msg = link.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=3)
    if msg is None:
        raise TimeoutError("local SITL position stream stopped")
    return msg


def fly(link, folder, name):
    M = mavutil.mavlink
    if not link.wait_heartbeat(timeout=15):
        raise TimeoutError("spawned SITL did not send a heartbeat")
    command(
        link,
        M.MAV_CMD_SET_MESSAGE_INTERVAL,
        M.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
        100000,
    )
    deadline = time.monotonic() + 90
    retry = 0
    while time.monotonic() < deadline:
        if time.monotonic() >= retry:
            link.set_mode("GUIDED")
            link.arducopter_arm()
            retry = time.monotonic() + 3
        link.recv_match(blocking=True, timeout=0.5)
        if link.motors_armed():
            break
    else:
        raise TimeoutError("SITL did not arm")
    command(link, M.MAV_CMD_REQUEST_MESSAGE, M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN)
    geo = link.recv_match(type="GPS_GLOBAL_ORIGIN", blocking=True, timeout=4)
    if geo is None:
        raise TimeoutError("EKF origin unavailable")
    origin = [
        (geo.latitude * 1e-7 - LAT) * METERS_PER_DEG,
        (geo.longitude * 1e-7 - LON) * LONGITUDE_SCALE,
    ]
    command(link, M.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 3)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        pos = position(link)
        if abs(pos.z + 3) < 0.4 and (folder / "receiving").exists():
            break
    else:
        raise TimeoutError("takeoff or LiDAR capture failed")
    start = pos.time_boot_ms
    guarded = name.startswith("west-east")
    elapsed = {}
    obstacle_stopped = False
    brake_event = None
    max_advance = 0.0
    for phase, n, e, speed, yaw_rate, minimum in COURSES[name]:
        if guarded:
            temp = folder / "target.tmp"
            temp.write_text(json.dumps([n - origin[0], e - origin[1]]))
            temp.replace(folder / "guard-target.json")
        set_phase(folder, phase)
        print(name, phase, flush=True)
        command(
            link,
            M.MAV_CMD_DO_CHANGE_SPEED,
            1,
            min(speed, GUARDED_SPEED_MPS) if guarded else speed,
            -1,
        )
        began = pos.time_boot_ms
        dwell = None
        obstacle_stop_since = None
        last_sent = -10000
        while pos.time_boot_ms - began < (minimum + 40) * 1000:
            now = pos.time_boot_ms
            new_detection = brake_event is None and (folder / "brake.json").exists()
            if new_detection:
                brake_event = json.loads((folder / "brake.json").read_text())
            if new_detection or now - last_sent >= 500:
                if brake_event is not None:
                    if link.flightmode != "BRAKE":
                        link.set_mode("BRAKE")
                else:
                    link.mav.set_position_target_local_ned_send(
                        0,
                        link.target_system,
                        link.target_component,
                        M.MAV_FRAME_LOCAL_NED,
                        2552 if guarded else 1528,
                        n - origin[0],
                        e - origin[1],
                        -3,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        math.pi / 2 if guarded else 0,
                        math.radians(yaw_rate),
                    )
                last_sent = now
            pos = position(link)
            remaining = math.hypot(pos.x + origin[0] - n, pos.y + origin[1] - e)
            horizontal_speed = math.hypot(pos.vx, pos.vy)
            if brake_event is not None:
                delta = np.array([pos.x, pos.y]) - brake_event["position_ne_m"]
                max_advance = max(
                    max_advance, float(delta @ brake_event["direction_ne"])
                )
            if (
                brake_event is not None
                and link.flightmode == "BRAKE"
                and horizontal_speed < STOP_SPEED_MPS
            ):
                if obstacle_stop_since is None:
                    obstacle_stop_since = pos.time_boot_ms
                elif pos.time_boot_ms - obstacle_stop_since >= STOP_HOLD_MS:
                    obstacle_stopped = True
                    break
            else:
                obstacle_stop_since = None
            if brake_event is None and remaining < 0.8 and abs(pos.z + 3) < 0.6:
                if dwell is None:
                    dwell = pos.time_boot_ms
            else:
                dwell = None
            if (
                dwell is not None
                and pos.time_boot_ms - dwell >= 2000
                and pos.time_boot_ms - began >= minimum * 1000
            ):
                break
        else:
            raise TimeoutError(f"{name}/{phase} waypoint not reached")
        elapsed[phase] = (pos.time_boot_ms - began) / 1000
        if obstacle_stopped:
            set_phase(folder, "obstacle-stop")
            break
    stopping_clearance = (
        brake_event["obstacle_ahead_m"] - max_advance
        if brake_event is not None
        else None
    )
    return {
        "scenario": name,
        "ekf_origin_city_ne_m": origin,
        "phase_seconds": elapsed,
        "route_seconds": (pos.time_boot_ms - start) / 1000,
        "stopped_for_obstacle": obstacle_stopped,
        "brake_event": brake_event,
        "max_advance_after_detection_m": max_advance if brake_event else None,
        "stopping_clearance_m": stopping_clearance,
        "final_horizontal_speed_mps": math.hypot(pos.vx, pos.vy),
        "final_target_distance_m": math.hypot(
            pos.x + origin[0] - COURSES[name][-1][1],
            pos.y + origin[1] - COURSES[name][-1][2],
        ),
    }


def record(args):
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    root = args.ardupilot.resolve()
    header = Path(__file__).with_name("SITL_ObstacleMaps.h")
    if header.read_bytes() != (root / "libraries/SITL" / header.name).read_bytes():
        raise ValueError("city survey differs between the two checkouts")
    # The sensor bridge uses a fixed loopback port; run one case at a time.
    env = dict(
        os.environ,
        SITL_OBSTACLE_MAP="city-1",
        FLIGHT_RISK_MAVLINK_ENDPOINT="udpin:127.0.0.1:15458",
        PYTHONDONTWRITEBYTECODE="1",
        MPLCONFIGDIR=str(folder / "mpl"),
    )
    if args.lidar_attack:
        env["SITL_LD06_ATTACK"] = args.lidar_attack
        env["SITL_LD06_ATTACK_MODE"] = args.attack_mode
    else:
        env.pop("SITL_LD06_ATTACK", None)
        env.pop("SITL_LD06_ATTACK_MODE", None)
    params = folder / "sensor.parm"
    params.write_text(
        "SERIAL5_PROTOCOL 11\n"
        "PRX1_TYPE 16\n"
        "SERIAL1_PROTOCOL 2\n"
        "AVOID_ENABLE 2\n"
        "AVOID_BEHAVE 1\n"
        "AVOID_MARGIN 2\n"
    )
    if args.scenario.startswith("west-east"):
        (folder / "trim-startup").touch()
    set_phase(folder, "startup")
    home_n = COURSES[args.scenario][0][1]
    home_e = COURSES[args.scenario][0][2]
    home = (
        f"{LAT + home_n / METERS_PER_DEG:.8f},"
        f"{LON + home_e / LONGITUDE_SCALE:.8f},54.15,90"
        if args.scenario in ("west-east", "west-east-obstacle", "west-east-spoof")
        else f"{LAT + home_n / METERS_PER_DEG:.8f},{LON},54.15,0"
    )
    with (
        closing(mavutil.mavlink_connection("udpin:127.0.0.1:0")) as link,
        (folder / "sitl.log").open("w") as log,
    ):
        port = link.port.getsockname()[1]
        sim = subprocess.Popen(
            [
                root / "build/sitl/bin/arducopter",
                "--speedup",
                str(args.speedup),
                "--model",
                "+",
                "-I",
                "43",
                "-O",
                home,
                "--serial0",
                "udpclient:127.0.0.1:15458",
                "--serial1",
                f"udpclient:127.0.0.1:{port}",
                "--serial5",
                "sim:ld06",
                "--defaults",
                f"{root}/Tools/autotest/default_params/copter.parm,{params}",
            ],
            cwd=folder,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        recorder = None
        try:
            recorder = subprocess.Popen(
                [
                    sys.executable,
                    Path(__file__).resolve(),
                    "--capture",
                    str(sim.pid),
                    str(folder),
                ],
                env=env,
            )
            meta = fly(link, folder, args.scenario)
            set_phase(folder, "done")
            if recorder.wait(timeout=10):
                raise RuntimeError("recorder failed")
            meta.update(
                speedup=args.speedup,
                lidar_attack=args.lidar_attack,
                attack_mode=args.attack_mode if args.lidar_attack else None,
                city_walls_m=city_walls(header).tolist(),
                home=home,
            )
            (folder / "route.json").write_text(json.dumps(meta, indent=2) + "\n")
            if args.scenario == "west-east" and meta["stopped_for_obstacle"]:
                raise RuntimeError("unexpected stop on the clear course")
            if args.scenario in ("west-east-obstacle", "west-east-spoof"):
                if (
                    not meta["stopped_for_obstacle"]
                    or meta["stopping_clearance_m"] <= 0
                ):
                    raise RuntimeError(
                        "did not hold a stop before the reported obstacle"
                    )
        finally:
            for process in (recorder, sim):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--scenario", choices=COURSES, default="inside")
    parser.add_argument("--speedup", type=float, default=1)
    parser.add_argument(
        "--lidar-attack",
        choices=("single", "box"),
        help="inject a LiDAR-frame wall or box into the simulated LD06 packets",
    )
    parser.add_argument(
        "--attack-mode",
        choices=("inject", "override"),
        default="inject",
        help="overlay the spoof on city returns or replace those readings",
    )
    parser.add_argument(
        "--ardupilot",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "ardupilot",
    )
    parser.add_argument("--capture", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.capture:
        capture(args.folder, args.capture)
    else:
        record(args)
