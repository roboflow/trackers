---
description: Download MOT benchmark datasets — MOT17 and SportsMOT — with a single command for tracker evaluation and development.
---

# Download Datasets

Download benchmark multi-object tracking datasets for evaluation and development. Supported datasets can be downloaded in full or filtered by split and asset type.

**What you'll learn:**

- Download MOT17 and SportsMOT benchmark datasets
- Select specific splits and asset types
- Use the download cache to avoid re-downloading

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/sportsmot-ground-truth-poster.webp" aria-label="SportsMOT ground-truth annotations">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/datasets/SportsMOT_v_-6Os86HzwCs_c001-1280x720.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>Visualization of ground-truth annotations for SportsMOT.</small></p>

---

## Install

Get started by installing the package.

```text
pip install trackers
```

For more options, see the [install guide](../guides/install.md).

---

## Available Datasets

The table below lists every dataset you can download, along with its splits, assets, and license. Assets include raw video frames, ground-truth bounding box annotations, and pre-computed detections.

|   Dataset    |                               Description                               |     Split      |                Assets                 |     License     |
| :----------: | :---------------------------------------------------------------------: | :------------: | :-----------------------------------: | :-------------: |
|   `mot17`    |    Pedestrian tracking with crowded scenes and frequent occlusions.     | `train`, `val` | `frames`, `annotations`, `detections` | CC BY-NC-SA 3.0 |
|   `mot17`    |                                                                         |     `test`     |        `frames`, `detections`         | CC BY-NC-SA 3.0 |
| `sportsmot`  | Sports broadcast tracking with fast motion and similar-looking targets. | `train`, `val` |        `frames`, `annotations`        |    CC BY 4.0    |
| `sportsmot`  |                                                                         |     `test`     |               `frames`                |    CC BY 4.0    |
| `dancetrack` |                             *Coming soon.*                              |       —        |                   —                   |        —        |
| `soccernet`  |                             *Coming soon.*                              |       —        |                   —                   |        —        |

`mot17` has no `annotations` for `test` (the official test-set ground truth is not public), and `sportsmot` has no `detections` for any split.

`dancetrack` and `soccernet` aren't downloadable via `trackers download` yet, but both are already usable with `trackers benchmark mcbyte` if you supply your own detection and frame directories — see [Benchmark Runner](benchmark-runner.md#step-1-get-your-data).

=== "CLI"

    Use `--list_available` to print available datasets, splits, and asset types.

    ```text
    trackers download --list_available
    ```

=== "Python"

    Iterate over the `Dataset` enum to list supported datasets.

    ```python
    from trackers import Dataset

    for dataset in Dataset:
        print(dataset.value)
    ```

---

## Quickstart

Pass a dataset name to download all of its splits and assets.

=== "CLI"

    Download the full MOT17 dataset.

    ```text
    trackers download --name mot17
    ```

=== "Python"

    Download the full MOT17 dataset.

    ```python
    from trackers import Dataset, download_dataset

    download_dataset(name=Dataset.MOT17)
    ```

---

## Selective Downloads

Full datasets can be large. Narrow your download to specific splits and asset types.

=== "CLI"

    Use `--split` and `--asset` to filter by split, asset type, or both.

    ```text
    trackers download --name mot17 --split train --asset annotations
    ```

    ```text
    trackers download --name mot17 --split train,val --asset annotations,frames
    ```

    ```text
    trackers download --name sportsmot --split val --asset annotations
    ```

=== "Python"

    Specify splits and assets as enums, strings, or lists of either.

    ```python
    from trackers import Dataset, DatasetAsset, DatasetSplit, download_dataset

    download_dataset(
        name=Dataset.MOT17,
        split=DatasetSplit.TRAIN,
        asset=DatasetAsset.ANNOTATIONS,
    )
    ```

    ```python
    from trackers import Dataset, DatasetAsset, DatasetSplit, download_dataset

    download_dataset(
        name=Dataset.MOT17,
        split=[DatasetSplit.TRAIN, DatasetSplit.VAL],
        asset=[DatasetAsset.ANNOTATIONS, DatasetAsset.FRAMES],
    )
    ```

    ```python
    from trackers import Dataset, DatasetAsset, DatasetSplit, download_dataset

    download_dataset(
        name=Dataset.SPORTSMOT,
        split=DatasetSplit.VAL,
        asset=DatasetAsset.ANNOTATIONS,
    )
    ```

---

## Output

Dataset files are extracted to the current directory by default. Set a custom output path to change this.

=== "CLI"

    Use `--output` to extract into a custom directory.

    ```text
    trackers download --name mot17 \
        --split train,val \
        --asset annotations,frames,detections \
        --output ./datasets
    ```

=== "Python"

    Use `output` to extract into a custom directory.

    ```python
    from trackers import Dataset, DatasetAsset, DatasetSplit, download_dataset

    download_dataset(
        name=Dataset.MOT17,
        split=[DatasetSplit.TRAIN, DatasetSplit.VAL],
        asset=[DatasetAsset.ANNOTATIONS, DatasetAsset.FRAMES, DatasetAsset.DETECTIONS],
        output="./datasets",
    )
    ```

The resulting directory structure after extraction.

```text
datasets/
└── mot17/
    ├── train/
    │   ├── MOT17-02-FRCNN/
    │   │   ├── det/
    │   │   │   └── det.txt
    │   │   ├── gt/
    │   │   │   └── gt.txt
    │   │   └── img1/
    │   │       ├── 000001.jpg
    │   │       ├── 000002.jpg
    │   │       └── ...
    │   ├── MOT17-04-FRCNN/
    │   │   ├── det/
    │   │   │   └── det.txt
    │   │   ├── gt/
    │   │   │   └── gt.txt
    │   │   └── img1/
    │   │       └── ...
    │   └── ...
    └── val/
        ├── MOT17-02-FRCNN/
        │   ├── det/
        │   │   └── det.txt
        │   ├── gt/
        │   │   └── gt.txt
        │   └── img1/
        │       └── ...
        └── ...
```

---

## Caching

Every downloaded ZIP is saved to `~/.cache/trackers` and verified with an MD5 checksum. Future runs skip the download and extract directly from the cache.

Extraction replaces files one at a time, each only when its new copy is complete. If it is interrupted, the output folder can therefore hold both new and old files. Run the same command again to complete it. Except on Windows, if the folder does not allow replacing an existing file, for example because it has no write permission, the file is written in place. This is deprecated, and an interrupted run can leave that file incomplete.

If you made hard links to a dataset file, downloading again replaces only the file in the output folder. The other links keep the old content, so link them again afterwards. In a folder that does not allow replacing files, a file with a second hard link is not written at all: the download stops with `PermissionError`.

=== "CLI"

    Use `--cache_dir` to store ZIPs in a custom location.

    ```text
    trackers download --name mot17 \
        --split train \
        --asset annotations \
        --cache_dir ./my-cache
    ```

=== "Python"

    Use `cache_dir` to store ZIPs in a custom location.

    ```python
    from trackers import Dataset, DatasetAsset, DatasetSplit, download_dataset

    download_dataset(
        name=Dataset.MOT17,
        split=DatasetSplit.TRAIN,
        asset=DatasetAsset.ANNOTATIONS,
        cache_dir="./my-cache",
    )
    ```

---

## CLI Reference

All arguments accepted by the `trackers download` command.

| Argument           | Description                                                                                             | Values                                |
| ------------------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `--name`           | Dataset to download. **Required** unless `--list_available` is given.                                   | `mot17`, `sportsmot`                  |
| `--list_available` | List datasets, splits and asset types without downloading.                                              | flag                                  |
| `--split`          | Splits to download, separated by commas. If omitted, all.                                               | `train`, `val`, `test`                |
| `--asset`          | Asset types to download, separated by commas. If omitted, all.                                          | `frames`, `annotations`, `detections` |
| `--output`         | Folder for the extracted files. If omitted, the current folder.                                         | path                                  |
| `--cache_dir`      | Folder for downloaded ZIP files, which are verified by MD5 and reused. If omitted, `~/.cache/trackers`. | path                                  |
