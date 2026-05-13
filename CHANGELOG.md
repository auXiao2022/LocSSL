# Changelog

All notable changes to LocSSL will be documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial public release of the LocSSL framework matching the manuscript
  submitted to *The Visual Computer*.
- ViT-S/16 student + EMA teacher with cosine momentum schedule.
- Dual-path SSL losses: global semantic alignment + masked reconstruction,
  local shallow feature alignment + relation-matrix consistency.
- KoLeo regularization on student image embeddings.
- Two-layer MLP pose head (translation + unit-quaternion rotation).
- Dataset preparation pipelines for RIO10, Oxford RobotCar, 7-Scenes.
- Reproducibility documentation (`docs/REPRODUCE.md`) and equation-to-code
  mapping (`docs/ALGORITHM.md`).

## [1.0.0] - to be tagged at submission of camera-ready

The first stable release will coincide with the camera-ready version of the
manuscript and will be archived on Zenodo with a permanent DOI.
