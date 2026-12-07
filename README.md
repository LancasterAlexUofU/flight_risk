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
CSV diagnostics go to `data/` by default. A blank instantaneous disagreement
means the reference walls supplied no usable evidence for that scan.
