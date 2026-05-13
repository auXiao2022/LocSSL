# `scripts/`

Standalone command-line utilities. Each script is self-contained and uses
only the standard library + ``numpy`` for I/O (no LocSSL-specific imports
required to run them).

## Dataset preparation

| Script                       | Purpose                                                      |
|------------------------------|--------------------------------------------------------------|
| `prepare_7scenes.py`         | Microsoft 7-Scenes → LocSSL canonical layout.                |
| `prepare_rio10.py`           | RIO10 → LocSSL canonical layout.                             |
| `prepare_robotcar.py`        | Oxford RobotCar (SDK-undistorted) → LocSSL canonical layout. |
| `build_pretrain_corpus.py`   | Stage every dataset's *training* RGB into ``__pretrain_corpus__/``. |

Run order:

```bash
python scripts/prepare_7scenes.py  --raw-root datasets/7scenes_raw  --output-root datasets/7scenes
python scripts/prepare_rio10.py    --raw-root datasets/rio10_raw    --output-root datasets/rio10
python scripts/prepare_robotcar.py --raw-root datasets/robotcar_raw --output-root datasets/robotcar \
    --traversals overcast_reference sun rain night

python scripts/build_pretrain_corpus.py --datasets-root datasets/
```

Each preparation script accepts ``--link-mode {symlink,hardlink,copy}`` so
you can avoid duplicating large image collections on disk.

## Notes on RobotCar SDK pre-processing

The official Oxford RobotCar SDK is required to (i) Bayer-debayer +
undistort the centre-camera images and (ii) interpolate per-image
SE(3) poses from the INS recordings. The expected SDK output that
``prepare_robotcar.py`` consumes is documented in detail at the top of
``prepare_robotcar.py``. We deliberately do not bundle the SDK so that
LocSSL has no non-MIT dependency.
