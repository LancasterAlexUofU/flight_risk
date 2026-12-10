## Dependencies ##

```bash
sudo apt install python3.13-tk
```

## Rolling LiDAR wall map

Use the SITL launch in `setup.txt` to supply pose and LD06 packets. From the
repository root, run `.venv/bin/python src/test_line_map.py` for the live plot.
The live input defaults to the horizontal scan plane used by this SITL ray caster.
Use `--scan-plane body` for a sensor mounted in the body frame.
Each blue prediction has a persistent wall ID and a motion-evidence score.
Repeated stationary scans refine the segment geometry. Confidence rises when a
change in viewpoint predicts the observed change in wall angle or distance.
The percentage is a heuristic score. The CSV also logs each wall's RMS
perpendicular matching error in meters.

The blue `#` label scores a persistent map wall. Its percentage is
`100 × verified_views / (verified_views + 3 + contradictions)`. A view earns
credit when motion would change the supporting line by at least 8 degrees or
0.4 m and the observation fits the world-fixed prediction better than the old
sensor-relative line. Three verified views with zero contradictions give 50%.
The mapper caps verified views at 32. On learning-enabled scans, ray or motion
contradictions increment the penalty and an accepted primary match reduces it
by one, down to zero.

The colored `S0`, `S1`, … labels score the individual segments in the current
scan. Each segment is projected into up to 12 earlier viewpoints. A viewpoint
can vote once if motion changes the predicted line by at least 8 degrees or
0.4 m. A matching span supports a fixed wall. Earlier rays extending well
through the predicted segment can contradict it. A segment repeating in sensor
coordinates while its world-fixed prediction lacks a matching span can also
supply conflict. A missing match alone supplies no vote. These checks run even
when map learning pauses.

For `s` supporting and `c` conflicting viewpoints, the two percentages are
`100 × s / (s + c + 1)` and `100 × c / (s + c + 1)`. The extra count reserves
weight for uncertainty. Four conflicting views give 0% support and 80% conflict.
With no informative views, the plot shows `unknown`. The CSV's
`scan_line_evidence` JSON array stores both fractions (0–1), vote counts and the
zero-based detection index for that scan. Indices can change each revolution.
These scores describe consistency with stationary geometry and the supplied
poses. Moving obstacles, pose error and scene changes can also cause conflict.

Run the deterministic box, street, visibility, lag and eviction tests with:

```bash
.venv/bin/python -m unittest discover -s src -p 'test_line_map*.py'
```

Capture a headless SITL run, then rerun the same inputs without flying again:

```bash
.venv/bin/python src/test_line_map.py --headless --scans 600 --record /tmp/city-scans.jsonl.gz
.venv/bin/python src/test_line_map.py --headless --replay /tmp/city-scans.jsonl.gz
```

Recordings contain one deskewed revolution, midpoint pose, speed and yaw rate
per row. Omit `--headless` during replay to inspect the predictions visually.
CSV diagnostics are off by default. Add `--csv /tmp/line-map.csv` to save
per-scan diagnostics. A blank instantaneous disagreement means the reference
walls supplied no usable evidence for that scan.

To view the saved offline static-scan example, replay the recording already in
`data/`:

```bash
.venv/bin/python src/test_line_map.py --replay data/static_lidar_spoof.gz
```

The line-map plot includes a four-rotor drone marker and forward direction.
For a recorded city flight, it also shows surveyed wall geometry, the flight
path, and the current drone pose in a separate ground-truth panel. The route
folder's `route.json` is detected automatically. For transformed attack
recordings stored elsewhere, pass the source flight metadata explicitly:

```bash
.venv/bin/python src/test_line_map.py --replay /tmp/flight-risk-attacks-v3/city-single-override.gz --ground-truth /tmp/flight-risk-city-west-east-v3/route.json
```

To make another example from a recording created by the capture command above,
freeze its first scan and replay the generated copy:

```bash
.venv/bin/python src/make_static_lidar_replay.py /tmp/city-scans.jsonl.gz /tmp/static-lidar.jsonl.gz
.venv/bin/python src/test_line_map.py --replay /tmp/static-lidar.jsonl.gz
```

These commands operate on local recordings for visualization; they do not
transmit data to a live sensor.

## City SITL flight tests

The west–east SITL courses send ArduPilot a Guided waypoint. The flight harness
requests BRAKE when LD06 reports a return within 4 m ahead and 0.8 m to either
side of the path to the waypoint. These courses use a 1 m/s cruise speed.
An obstacle run must hold below 0.10 m/s for three seconds and stop short of
the first reported obstacle position. See `route.json` for the measured speed
and estimated clearance. Replays start at the first horizontal movement.

```bash
.venv/bin/python -B src/city_sitl_flight.py --scenario west-east /tmp/city-clear
.venv/bin/python -B src/city_sitl_flight.py --scenario west-east-obstacle /tmp/city-building
.venv/bin/python src/test_line_map.py --replay /tmp/city-building/scans.jsonl.gz
```

These courses start a local ArduCopter process with the custom `city-1`
LD06 ray caster. The recorder uses the live scan reader and the EKF pose from
MAVLink. Evaluation replays the recorded inputs through the mapper. Only the
evaluator reads the surveyed building segments. It aligns them using the EKF's
reported global origin.

From the repository root, with the custom SITL binary built in the sibling
`ardupilot` checkout, run one course at a time. Use fresh output directories.
The recorder binds loopback port 14600 and uses Linux process socket ownership
to select packets from the launched simulator. The evaluator rejects a capture if fewer than 95% of route scans have 740–765 rays. The default
speedup is 1.

```bash
.venv/bin/python -B src/city_sitl_flight.py --scenario inside /tmp/city-inside
.venv/bin/python -B src/test_city_sitl.py /tmp/city-inside
.venv/bin/python -B src/city_sitl_flight.py --scenario outside /tmp/city-outside
.venv/bin/python -B src/test_city_sitl.py /tmp/city-outside
.venv/bin/python -B src/city_sitl_flight.py --scenario maneuvers /tmp/city-maneuvers
.venv/bin/python -B src/test_city_sitl.py /tmp/city-maneuvers
```

The evaluator returns exit code 1 for a failed acceptance check. Each completed
evaluation writes `summary.json`, `evaluation.csv` (one row per route scan),
and `wall-tracks.png` (the worst duplicate frame and the track-count history).
The plot uses gray for the survey, blue for assigned tracks, red for overlapping
duplicates, and orange for unassigned tracks. Inspect the flight with
`.venv/bin/python src/test_line_map.py --replay /tmp/city-inside/scans.jsonl.gz`.

A track must be within 15 degrees of a survey segment, with both endpoints
within 1 m of that finite segment, to receive an assignment. Two IDs on one
face count as duplicates when their overlap is at least 25 cm and half of the
shorter projected span. Disjoint fragments are counted separately. Final-hover
coverage checks whether each face visible on at least 12 first-hit bearings
(0.5-degree spacing, 12 m range) has a corresponding map track. All numerical
pass criteria are in `src/test_city_sitl.py`.
