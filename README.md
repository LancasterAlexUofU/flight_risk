# Flight Risk

Flight Risk is a **proof of concept**, not a finished flight-safety system. It uses ArduCopter software-in-the-loop (SITL), a simulated LD06 lidar, and a rolling line map to explore how inconsistent sensor readings might be detected. The experiments can stop and assess a suspicious return and request a resume, but they do not reliably handle every repeated or disappearing wall, and reaching the destination is not guaranteed. Do not use this experiment to bypass obstacle avoidance on a real aircraft.

## Setup on Linux

The automated flight harness uses Linux process information and local UDP sockets. The steps below assume Ubuntu or a similar Debian-based system, a graphical desktop for replay windows, and sibling checkouts named `flight_risk` and `ardupilot`.

### 1. Python environment

Install Python 3.13 with Tk support and FFmpeg (needed for MP4 export). Package availability varies by Ubuntu version; use the Tk package matching the Python interpreter you install:

```bash
sudo apt update
sudo apt install python3.13 python3.13-venv python3.13-tk ffmpeg git
```

From this repository, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create and populate `.venv` from `pyproject.toml` and `uv.lock`:

```bash
cd /path/to/flight_risk
uv sync --locked
.venv/bin/python -c "import numpy, scipy, pymavlink, matplotlib, tkinter; print('Python dependencies ready')"
```

`.python-version` selects Python 3.13. The project dependencies are NumPy, SciPy, pymavlink, and Matplotlib; the lock file also records the development tools. The Tk package must be usable by the Python interpreter in `.venv`; if a replay reports that `tkinter` is missing, recreate the environment using a Python 3.13 installation with Tk support. The commands below use `.venv/bin/python` directly, so activation is optional.

### 2. Download and build ArduPilot

Follow the [ArduPilot Linux setup guide](https://ardupilot.org/dev/docs/building-setup-linux.html) for its build dependencies. The following puts ArduPilot next to this repository. The revision shown is the one used by the working local build; other revisions may require adapting the simulator changes.

```bash
cd /path/to
git clone https://github.com/ArduPilot/ardupilot.git
cd ardupilot
git checkout 7246115bd69dd038d204916b6184c6fe3939cfef
git submodule update --init --recursive
Tools/environment_install/install-prereqs-ubuntu.sh -y
```

The prerequisites script installs system packages and may ask for administrator access. Follow its instructions if it asks you to start a new shell.

Copy the modified simulator files into the ArduPilot checkout, then configure and build SITL. These commands overwrite files in that checkout; back up any changes you want to keep first.

```bash
cd /path/to/flight_risk
cp src/SITL.cpp src/SITL_ObstacleMaps.h src/SIM_PS_LD06.cpp ../ardupilot/libraries/SITL/
cd ../ardupilot
./waf configure --board sitl
./waf copter
```

Keep the `SITL.h` supplied by the pinned ArduPilot checkout: the repository's `src/SITL.h` differs from the header used by the tested build. If using a different ArduPilot revision, compare the files and port the simulator changes instead of assuming the copies are compatible. Recopy the modified C++ files and rerun `./waf copter` after changing them; Python changes do not require a rebuild.

The flight harness defaults to `../ardupilot/build/sitl/bin/arducopter`. If your checkout is elsewhere, pass `--ardupilot /path/to/ardupilot`. The surveyed `SITL_ObstacleMaps.h` in both checkouts must match.

## Run a flight

Run commands from the `flight_risk` directory. Each flight needs a **new output directory**; the program creates it. Run one flight at a time because the lidar bridge uses fixed local UDP ports. The flight may take a little time to start and finish.

```bash
# Clear course
.venv/bin/python -B src/city_sitl_flight.py /tmp/clear --scenario west-east

# Course with a real building on the route
.venv/bin/python -B src/city_sitl_flight.py /tmp/building --scenario west-east-obstacle

# Inject a sensor-relative wall and request resume after a suspect verdict
.venv/bin/python -B src/city_sitl_flight.py /tmp/wall \
  --scenario west-east-spoof --lidar-attack single --attack-mode inject \
  --suspect-action resume

# Inject a sensor-relative box
.venv/bin/python -B src/city_sitl_flight.py /tmp/box \
  --scenario west-east-spoof --lidar-attack box --attack-mode inject \
  --suspect-action resume
```

The output directory contains `scans.jsonl.gz`, `route.json`, `sitl.log`, and assessment files when checks occur. Inspect `route.json` for `reached_final_target`, the final distance, the check result, and whether resume was requested. A successful process exit alone does not prove arrival.

## Replay and export

```bash
# Open a recorded flight in a window
.venv/bin/python src/test_line_map.py --replay /tmp/wall/scans.jsonl.gz

# Save an MP4 without opening a window
.venv/bin/python src/test_line_map.py --replay /tmp/wall/scans.jsonl.gz \
  --headless --video /tmp/wall-replay.mp4

# Open the exported video on a Linux desktop
xdg-open /tmp/wall-replay.mp4
```

The replay shows lidar points and extracted lines, blue predicted map walls, and the flight path with surveyed geometry when `route.json` is beside the recording. It reprocesses recorded scans; it does not rerun the flight. The score graph is hidden by default in replays. Add `--score-graph` to show it, `--scan-title` for the scan count and other diagnostics, `--video-fps 10` to set video frame rate, or `--csv /tmp/line-map.csv` to save per-scan diagnostics. `--ground-truth /path/to/route.json` supplies survey metadata when replaying a recording stored elsewhere. Files under `/tmp` may be cleared on reboot.

The wall percentages are heuristic evidence of consistency with stationary geometry as the viewpoint changes, not probabilities that an obstacle is fake. The simulation's obstacle check is separate from these plotted scores.

## Command reference

| Command or option | Purpose |
| --- | --- |
| `city_sitl_flight.py FOLDER` | Start SITL, fly a scenario, and record scans in a new folder. |
| `--scenario west-east` | Fly the clear west-to-east course. |
| `--scenario west-east-obstacle` | Fly toward the surveyed building. |
| `--scenario west-east-spoof` | Fly the spoof-test course. |
| `--lidar-attack single` / `box` | Inject a sensor-relative line or box. |
| `--attack-mode inject` / `override` | Overlay spoofed returns on city readings, or replace readings; `inject` is the default. |
| `--suspect-action resume` / `stop` | Resume after a sensor-fixed suspect verdict, or stay stopped; `resume` is the default. Unknown and world-consistent results remain stopped. |
| `--ardupilot PATH` | Use an ArduPilot checkout other than the sibling directory. |
| `test_line_map.py --replay FILE` | Visualize a saved scan recording. |
| `--headless --video FILE.mp4` | Render replay video without a GUI; requires FFmpeg. |
| `--score-graph`, `--scan-title`, `--csv FILE` | Show replay diagnostics or save per-scan data. |

For the additional `inside`, `outside`, and `maneuvers` courses and manual SITL launch, see `setup.txt` and the script's `--help` output. Evaluate a completed compatible city recording with `.venv/bin/python -B src/test_city_sitl.py /tmp/city-inside`.

## Tests

```bash
.venv/bin/python -B -m unittest discover -s src -p 'test_line_map*.py'
.venv/bin/python -B -m unittest discover -s src -p 'test_scan_confidence*.py'
```

These tests exercise mapping and confidence logic. They do not replace a live SITL flight test or prove that a drone will reach its destination.
