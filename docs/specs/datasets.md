---
id: datasets
type: module-design
status: draft
title: Neuromorphic datasets
parent: architecture
---

## Responsibility

`datasets` prepares event datasets on disk and loads them as raw events or frames.
`NeuromorphicDatasetFolder` runs one pipeline: validate config, prepare raw data,
select a builder, build, then hand the result to torchvision's `DatasetFolder`.

## Boundary

- Within the package, depends only on `configure` and `logger`. It also uses
  torchvision, the scientific stack and Hugging Face `datasets`.
- New datasets subclass `NeuromorphicDatasetFolder` and supply download, extraction and
  raw-format steps. `SpeechCommands` and `I2EDataset` are plain `Dataset` instances
  outside this pipeline.
- `rars` is a required dependency. `ESImageNet` imports it only when extracting
  the multipart RAR archive.
- `I2EDataset` reads pre-converted I2E events from the Hugging Face Hub into the
  Hugging Face cache, not `root/`. It imports `datasets` inside its constructor, so
  importing the package stays fast.

## On-disk contract

Under `root/`, `download/` and `extract/` lead to `events_np/` (`events_h5/` for SHD and
SSC), which is the raw root. Frame caches are siblings, named from their parameters:
`frames_number_{N}_split_by_{time|number}/`, `duration_{D}/`, or a custom directory
name.

- An existing processed directory is reused with no content check, so distinct custom
  integrate functions need distinct directory names.
- `ESImageNet` timestamps are step indices from 1 to 8. With `split_by="time"`,
  it rejects eight or more frames before raw data preparation or cache reuse.
- When splitting by time into multiple frames, the shared event integrator warns
  if the integer frame width is zero. All events still go to the last frame.
  Cache hits skip integration and this warning.
- When integration behavior changes, users must delete cached directories, and the
  changelog must tell them to.
- `<dir>.building` exists during a build and is left behind on failure. The next run
  raises instead of loading partial results, and the user removes the partial output.
- SSC and SHD need separate roots. In both event and frame mode, labels before
  `target_transform` are the original HDF5 IDs. Each frame split must have exactly
  the decimal class directories `0` through `19` (SHD) or `34` (SSC). Read the
  IDs from the directory names even when reusing an existing cache.

`configure` sets preprocessing thread count and NPZ compression; `architecture` covers
how it is read.

## Known limitations

- ASL-DVS, DVS128 Gesture, DVS-Lip, HARDVS, N-Caltech101, N-MNIST and Nav Gesture
  require manual download.
