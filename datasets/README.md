# `datasets/`

This directory is intentionally tracked but its data subdirectories are
ignored by `.gitignore`. **No image data ships with this repository.**

Run the preparation scripts (see [`docs/DATA.md`](../docs/DATA.md)) to
populate one or more of the following:

```
datasets/
├── 7scenes/        # scripts/prepare_7scenes.py
├── rio10/          # scripts/prepare_rio10.py
├── robotcar/       # scripts/prepare_robotcar.py
└── <name>/__pretrain_corpus__/   # scripts/build_pretrain_corpus.py
```

Each subdirectory becomes self-documenting: every prepared scene/sequence
folder contains a small `README.md` with the source URL, license, and
frame counts produced by the corresponding preparation script.

## License reminder

All three benchmarks have research-only or non-commercial licenses. Obtain
the data from the original providers and respect their terms:

- **7-Scenes** — Microsoft Research License — <https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/>
- **RIO10** — research-only, registration required — <https://waldjohannau.github.io/RIO10/>
- **Oxford RobotCar** — CC BY-NC-SA 4.0 — <https://robotcar-dataset.robots.ox.ac.uk/>

The Oxford RobotCar preparation also assumes you have run the official
Oxford RobotCar SDK to (a) Bayer-debayer + undistort the centre camera
images, and (b) interpolate per-image poses from the INS stream. See the
top docstring of `scripts/prepare_robotcar.py` for the exact expected
output layout.
