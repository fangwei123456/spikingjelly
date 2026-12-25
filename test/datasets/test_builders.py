import struct
from pathlib import Path

import h5py
import numpy as np
import pytest
import rars
import torch
from torch.utils.data import DataLoader

from spikingjelly.datasets import base
from spikingjelly.datasets.es_imagenet import ESImageNet
from spikingjelly.datasets.shd import (
    SHDFrameCustomIntegrateBuilder,
    SHDFrameFixedNumberBuilder,
    SpikingHeidelbergDigits,
    SpikingSpeechCommands,
)
from spikingjelly.datasets import bullying10k, cifar10_dvs, nav_gesture
from spikingjelly.datasets.speechcommands import SpeechCommands


def _fixed_number_config(root: Path) -> base.NeuromorphicDatasetConfig:
    return base.NeuromorphicDatasetConfig(
        root=root,
        train=True,
        data_type="frame",
        frames_number=2,
        split_by="number",
    )


def test_frame_builder_preserves_directory_structure_and_event_loader(
    tmp_path, monkeypatch
):
    root = tmp_path / "dataset"
    raw_root = root / "events"
    sample_dir = raw_root / "class0"
    sample_dir.mkdir(parents=True)
    sample_file = sample_dir / "sample.npz"
    np.savez(
        sample_file,
        x=np.array([0, 1]),
        y=np.array([0, 1]),
        t=np.array([0, 1]),
        p=np.array([0, 1]),
    )
    expected = np.arange(16).reshape(2, 2, 2, 2)

    def integrate(event_loader, events_file, output_dir, **_):
        assert set(event_loader(events_file)) == {"x", "y", "t", "p"}
        np.savez(output_dir / events_file.name, frames=expected)

    monkeypatch.setattr(
        base.utils,
        "integrate_events_file_to_frames_file_by_fixed_frames_number",
        integrate,
    )
    processed_root, loader = base.FrameFixedNumberBuilder(
        _fixed_number_config(root), raw_root, 2, 2
    ).build()

    output_file = processed_root / "class0" / "sample.npz"
    assert np.array_equal(loader(output_file), expected)
    assert not (root / "frames_number_2_split_by_number.building").exists()


def test_event_loader_supports_structured_npy(tmp_path):
    events = np.array([(1, 2)], dtype=[("t", "i8"), ("x", "i8")])
    sample = tmp_path / "sample.npy"
    np.save(sample, events)
    cfg = base.NeuromorphicDatasetConfig(tmp_path, True, data_type="event")

    loaded = base.EventBuilder(cfg, tmp_path).get_loader()(sample)

    assert np.array_equal(loaded, events)


def test_custom_frame_builder_saves_integrated_frames(tmp_path):
    root = tmp_path / "dataset"
    raw_root = root / "events"
    sample_dir = raw_root / "class0"
    sample_dir.mkdir(parents=True)
    np.savez(sample_dir / "sample.npz", x=np.array([1]))
    expected = np.arange(8).reshape(1, 2, 2, 2)
    cfg = base.NeuromorphicDatasetConfig(
        root=root,
        train=None,
        data_type="frame",
        custom_integrate_function=lambda events, height, width: expected,
    )

    processed_root, loader = base.FrameCustomIntegrateBuilder(
        cfg, raw_root, 2, 2
    ).build()

    assert np.array_equal(loader(processed_root / "class0" / "sample.npz"), expected)


@pytest.mark.parametrize(
    "builder_type", [base.FrameCustomIntegrateBuilder, SHDFrameCustomIntegrateBuilder]
)
@pytest.mark.parametrize("name, expected", [(None, "lambda"), ("custom", "custom")])
def test_custom_lambda_directory_on_windows(
    tmp_path, monkeypatch, builder_type, name, expected
):
    cfg = base.NeuromorphicDatasetConfig(
        root=tmp_path,
        train=True,
        data_type="frame",
        custom_integrate_function=lambda *_: None,
        custom_integrated_frames_dir_name=name,
    )
    builder = (
        builder_type(cfg, tmp_path, 2, 2)
        if builder_type is base.FrameCustomIntegrateBuilder
        else builder_type(cfg, tmp_path, 2)
    )
    with monkeypatch.context() as patch:
        patch.setattr(base.os, "name", "nt")
        assert builder.processed_root == tmp_path / expected


@pytest.mark.parametrize("data_type", ["event", "frame"])
@pytest.mark.parametrize(
    "dataset_cls", [cifar10_dvs.CIFAR10DVS, cifar10_dvs.CIFAR10DVSTEBNSplit]
)
def test_interrupted_tebn_split_is_not_reused(
    tmp_path, monkeypatch, data_type, dataset_cls
):
    sample_dir = tmp_path / "events_np" / "airplane"
    sample_dir.mkdir(parents=True)
    np.savez(sample_dir / "sample.npz", x=[0], y=[0], t=[0], p=[0])

    def fail_split(root):
        (root / "test").mkdir()
        raise OSError("copy failed")

    monkeypatch.setattr(cifar10_dvs, "_move_data", fail_split)
    with pytest.raises(OSError, match="copy failed"):
        cifar10_dvs.CIFAR10DVSTEBNSplit(tmp_path, train=False)
    assert (tmp_path / "events_np.tebn_split.building").is_file()
    with pytest.raises(RuntimeError, match="unfinished TEBN split"):
        dataset_cls(
            tmp_path,
            data_type=data_type,
            frames_number=2 if data_type == "frame" else None,
            split_by="number" if data_type == "frame" else None,
            **(
                {"train": False}
                if dataset_cls is cifar10_dvs.CIFAR10DVSTEBNSplit
                else {}
            ),
        )
    assert not (tmp_path / "frames_number_2_split_by_number").exists()


@pytest.mark.parametrize(
    "dataset_cls", [cifar10_dvs.CIFAR10DVS, cifar10_dvs.CIFAR10DVSTEBNSplit]
)
def test_interrupted_tebn_frame_split_is_not_reused(tmp_path, monkeypatch, dataset_cls):
    (tmp_path / "events_np").mkdir()
    sample_dir = tmp_path / "frames_number_2_split_by_number" / "airplane"
    sample_dir.mkdir(parents=True)
    np.savez(sample_dir / "sample.npz", frames=np.zeros((2, 2, 2, 2)))

    def fail_split(root):
        (root / "test").mkdir()
        raise OSError("copy failed")

    monkeypatch.setattr(cifar10_dvs, "_move_data", fail_split)
    kwargs = {"data_type": "frame", "frames_number": 2, "split_by": "number"}
    with pytest.raises(OSError, match="copy failed"):
        cifar10_dvs.CIFAR10DVSTEBNSplit(tmp_path, train=False, **kwargs)
    with pytest.raises(RuntimeError, match="unfinished TEBN split"):
        dataset_cls(
            tmp_path,
            **kwargs,
            **(
                {"train": False}
                if dataset_cls is cifar10_dvs.CIFAR10DVSTEBNSplit
                else {}
            ),
        )


@pytest.mark.parametrize(
    "dataset_cls", [cifar10_dvs.CIFAR10DVS, cifar10_dvs.CIFAR10DVSTEBNSplit]
)
def test_completed_frames_load_during_interrupted_raw_split(tmp_path, dataset_cls):
    (tmp_path / "events_np").mkdir()
    (tmp_path / "events_np.tebn_split.building").touch()
    sample_dir = tmp_path / "frames_number_2_split_by_number" / "test" / "airplane"
    sample_dir.mkdir(parents=True)
    np.savez(sample_dir / "sample.npz", frames=np.zeros((2, 2, 2, 2)))

    dataset = dataset_cls(
        tmp_path,
        data_type="frame",
        frames_number=2,
        split_by="number",
        **({"train": False} if dataset_cls is cifar10_dvs.CIFAR10DVSTEBNSplit else {}),
    )

    assert len(dataset) == 1


def test_interrupted_frame_build_is_not_reused(tmp_path):
    root = tmp_path / "dataset"
    raw_root = root / "events"
    sample_dir = raw_root / "class0"
    sample_dir.mkdir(parents=True)
    np.savez(sample_dir / "sample.npz", x=np.array([1]))

    def fail(*_):
        raise RuntimeError("integration failed")

    cfg = base.NeuromorphicDatasetConfig(
        root=root,
        train=None,
        data_type="frame",
        custom_integrate_function=fail,
        custom_integrated_frames_dir_name="processed",
    )
    builder = base.FrameCustomIntegrateBuilder(cfg, raw_root, 2, 2)

    with pytest.raises(RuntimeError, match="integration failed"):
        builder.build()

    assert (root / "processed.building").exists()
    with pytest.raises(RuntimeError, match="unfinished"):
        builder.build()


def test_interrupted_raw_preparation_is_not_reused(tmp_path):
    class FailingDataset(base.NeuromorphicDatasetFolder):
        @classmethod
        def get_H_W(cls):
            return 2, 2

        @classmethod
        def resource_url_md5(cls):
            return []

        @classmethod
        def downloadable(cls):
            return True

        @classmethod
        def extract_downloaded_files(cls, download_root, extract_root):
            pass

        @classmethod
        def create_raw_from_extracted(cls, extract_root, raw_root):
            raise RuntimeError("conversion failed")

    with pytest.raises(RuntimeError, match="conversion failed"):
        FailingDataset(tmp_path)

    assert (tmp_path / "events_np.building").exists()
    with pytest.raises(RuntimeError, match="unfinished"):
        FailingDataset(tmp_path)


def test_es_imagenet_extracts_multipart_rar(tmp_path):
    member = "ES-imagenet-0.18/train/class0/sample.npz"
    payload = bytes(range(256)) * 384
    archive = rars.RarBuilder(level=0, volume_size=4096)
    archive.add_bytes(payload, member)
    volumes = archive.write(tmp_path / "ES-imagenet-0.18.part01.rar")

    ESImageNet.extract_downloaded_files(tmp_path, tmp_path / "extract")
    assert (tmp_path / "extract" / member).read_bytes() == payload

    volumes[1].unlink()
    with pytest.raises(rars.MissingVolume):
        ESImageNet.extract_downloaded_files(tmp_path, tmp_path / "incomplete")


@pytest.mark.parametrize(("frames_number", "cached"), [(8, True), (9, False)])
def test_es_imagenet_rejects_time_split_before_preparation_or_cache_reuse(
    tmp_path, frames_number, cached
):
    if cached:
        (tmp_path / "events_np").mkdir()
        sample_dir = tmp_path / f"frames_number_{frames_number}_split_by_time/train/0"
        sample_dir.mkdir(parents=True)
        np.savez(sample_dir / "sample.npz", frames=np.zeros((frames_number, 2, 1, 1)))
    else:
        (tmp_path / "events_np.building").touch()

    with pytest.raises(ValueError, match="ESImageNet.*1 to 8"):
        ESImageNet(
            tmp_path, data_type="frame", frames_number=frames_number, split_by="time"
        )


def test_es_imagenet_builder_only_overrides_event_format(tmp_path):
    sample_dir = tmp_path / "events_np/train/class0"
    sample_dir.mkdir(parents=True)
    np.savez(
        sample_dir / "sample.npz",
        pos=[[0, 1, t] for t in range(1, 8)],
        neg=[[1, 0, 8]],
    )
    events, _ = ESImageNet(tmp_path, frames_number=8, split_by="time")[0]
    assert set(events) == {"x", "y", "t", "p"}
    np.testing.assert_array_equal(events["t"], np.arange(1, 9))
    for mode, counts in (("time", [1] * 6 + [2]), ("number", [1] * 8)):
        frames, _ = ESImageNet(
            tmp_path, data_type="frame", frames_number=len(counts), split_by=mode
        )[0]
        np.testing.assert_array_equal(frames.sum(axis=(1, 2, 3)), counts)
        assert frames[:, 1, 0, 1].sum() == 7
        assert frames[-1, 0, 1, 0] == 1


def test_shd_builder_reuses_common_split_and_thread_lifecycle(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    raw_root = root / "events"
    raw_root.mkdir(parents=True)
    with h5py.File(raw_root / "shd_train.h5", "w") as h5_file:
        h5_file.create_dataset("labels", data=np.array([1, 0]))

    def integrate(
        h5_file,
        sample_index,
        output_dir,
        split_by,
        frames_num,
        W,
    ):
        label = int(h5_file["labels"][sample_index])
        np.savez(
            output_dir / str(label) / str(sample_index),
            frames=np.full((frames_num, W), sample_index),
        )

    monkeypatch.setattr(
        "spikingjelly.datasets.shd."
        "_integrate_events_file_to_frames_file_by_fixed_frames_number",
        integrate,
    )
    processed_root, loader = SHDFrameFixedNumberBuilder(
        _fixed_number_config(root),
        raw_root,
        W=4,
        splits=("train",),
        n_classes=2,
    ).build()

    for sample_index, label in enumerate((1, 0)):
        frames = loader(processed_root / "train" / str(label) / f"{sample_index}.npz")
        assert np.array_equal(frames, np.full((2, 4), sample_index))


def test_shd_event_dataset_works_with_spawn_workers(tmp_path):
    raw_root = tmp_path / "events_h5"
    raw_root.mkdir()
    with h5py.File(raw_root / "shd_train.h5", "w") as h5_file:
        spikes = h5_file.create_group("spikes")
        spikes.create_dataset("times", data=np.array([[0.1, 0.2], [0.3, 0.4]]))
        spikes.create_dataset("units", data=np.array([[1, 2], [3, 4]]))
        h5_file.create_dataset("labels", data=np.array([1, 0]))

    dataset = SpikingHeidelbergDigits(tmp_path, train=True, data_type="event")
    dataset[0]
    old_h5_file = dataset.h5_file
    dataset.h5_file_pid = -1
    dataset[0]
    assert not old_h5_file.id.valid
    samples = list(
        DataLoader(
            dataset,
            batch_size=None,
            num_workers=1,
            multiprocessing_context="spawn",
        )
    )

    assert len(samples) == 2
    assert [sample[1].item() for sample in samples] == [1, 0]


@pytest.mark.parametrize(
    "dataset_cls, n_classes, splits, kwargs",
    [
        (SpikingHeidelbergDigits, 20, ("train", "test"), {"train": True}),
        (SpikingSpeechCommands, 35, ("train", "valid", "test"), {"split": "train"}),
    ],
)
def test_shd_and_ssc_frame_labels_match_event_labels(
    tmp_path, dataset_cls, n_classes, splits, kwargs, recwarn
):
    raw_root = tmp_path / "events_h5"
    raw_root.mkdir()
    prefix = "shd" if dataset_cls is SpikingHeidelbergDigits else "ssc"
    labels = np.arange(n_classes)
    for split in splits:
        with h5py.File(raw_root / f"{prefix}_{split}.h5", "w") as h5_file:
            spikes = h5_file.create_group("spikes")
            spikes.create_dataset("times", data=np.tile([0.1, 0.2], (n_classes, 1)))
            # The active unit of each sample identifies its class.
            spikes.create_dataset("units", data=np.stack([labels, labels], axis=1))
            h5_file.create_dataset("labels", data=labels)

    events = dataset_cls(tmp_path, data_type="event", **kwargs)
    assert [label for _, label in events] == labels.tolist()
    assert not recwarn

    frame_args = dict(data_type="frame", frames_number=2, split_by="number", **kwargs)
    dataset = dataset_cls(tmp_path, **frame_args)
    assert "old frame labels" in str(recwarn.pop(UserWarning).message)
    assert len(dataset) == n_classes
    assert dataset.classes == [str(i) for i in range(n_classes)]
    assert dataset.class_to_idx == {str(i): i for i in range(n_classes)}
    for (frames, label), target in zip(dataset, dataset.targets, strict=True):
        assert label == target == np.asarray(frames).sum(axis=0).argmax()

    sample = Path(dataset.samples[0][0])
    renamed = sample.rename(sample.with_name("cached.npz"))
    cached = dataset_cls(tmp_path, **frame_args)
    assert (str(renamed), dataset.targets[0]) in cached.samples
    assert cached.targets == dataset.targets
    (dataset.processed_root / "train" / "1").rename(tmp_path / "missing_class")
    with pytest.raises(ValueError, match="Missing.*'1'"):
        dataset_cls(tmp_path, **frame_args)


def test_speechcommands_loads_waveform_and_label(tmp_path, monkeypatch):
    dataset = SpeechCommands.__new__(SpeechCommands)
    dataset._path = str(tmp_path)
    dataset._walker = ["yes/speaker_nohash_0.wav"]
    dataset.label_dict = {"yes": 3}
    dataset.transform = None
    dataset.silence_cnt = 0
    monkeypatch.setattr(
        "spikingjelly.datasets.speechcommands.torchaudio.load",
        lambda _: (torch.tensor([[-2.0, 1.0]]), 16000),
    )

    waveform, label = dataset[0]

    assert torch.equal(waveform, torch.tensor([[-1.0, 0.5]]))
    assert label == 3


def test_speechcommands_discovers_noise_after_download(tmp_path, monkeypatch):
    def download(_, root, **__):
        (Path(root) / "archive.tar.gz").touch()

    def extract(_, path):
        path = Path(path)
        noise_dir = path / "_background_noise_"
        noise_dir.mkdir(parents=True)
        (noise_dir / "noise.wav").touch()
        (path / "testing_list.txt").touch()

    monkeypatch.setattr("spikingjelly.datasets.speechcommands.download_url", download)
    monkeypatch.setattr("spikingjelly.datasets.speechcommands.extract_archive", extract)

    dataset = SpeechCommands(
        {"_silence_": 0},
        str(tmp_path),
        silence_cnt=1,
        url="https://example.com/archive.tar.gz",
        split="test",
        download=True,
    )

    assert dataset.noise_list == [
        str(
            tmp_path / "SpeechCommands" / "archive" / "_background_noise_" / "noise.wav"
        )
    ]


@pytest.mark.parametrize(
    "silence_cnt, expected",
    [(0, [2 / 3, 1 / 3, 1 / 3]), (1, [0.4, 0.2, 0.2, 0.4])],
)
def test_speechcommands_weights_accept_non_contiguous_labels(
    tmp_path, silence_cnt, expected
):
    path = tmp_path / "SpeechCommands" / "speech_commands_v0.02"
    for word, count in (("yes", 2), ("no", 1)):
        (path / word).mkdir(parents=True)
        for index in range(count):
            (path / word / f"speaker_nohash_{index}.wav").touch()
    (path / "validation_list.txt").write_text("")
    (path / "testing_list.txt").write_text("")

    # "_silence_" takes label 0, so the training files only use labels 1 and 2.
    dataset = SpeechCommands(
        {"_silence_": 0, "yes": 1, "no": 2},
        str(tmp_path),
        silence_cnt=silence_cnt,
        split="train",
    )

    assert dataset.weights.tolist() == pytest.approx(expected)


def test_bullying10k_split_does_not_depend_on_listing_order(tmp_path, monkeypatch):
    listdir, walk = bullying10k.os.listdir, bullying10k.os.walk

    def split(reverse: bool) -> list:
        extract_root = tmp_path / f"extract_{reverse}"
        raw_root = tmp_path / f"raw_{reverse}"
        raw_root.mkdir()
        for category in ("handshake", "kicking"):
            for sample in range(3):
                sample_dir = extract_root / category / f"s{sample}"
                sample_dir.mkdir(parents=True)
                for index in range(2):
                    (sample_dir / f"f{index}.npy").touch()

        def reordered_walk(top):
            for dir_path, dir_names, file_names in walk(top):
                dir_names.sort(reverse=reverse)
                yield dir_path, dir_names, sorted(file_names, reverse=reverse)

        converted = []
        monkeypatch.setattr(
            bullying10k.os,
            "listdir",
            lambda path: sorted(listdir(path), reverse=reverse),
        )
        monkeypatch.setattr(bullying10k.os, "walk", reordered_walk)
        monkeypatch.setattr(
            bullying10k,
            "_convert_npy_to_npz",
            lambda path, dst_dir, label: converted.append(
                (dst_dir.name, Path(path).relative_to(extract_root).as_posix())
            ),
        )
        bullying10k.Bullying10kClassification.create_raw_from_extracted(
            extract_root, raw_root
        )
        return sorted(name for split_name, name in converted if split_name == "test")

    expected = [
        "handshake/s0/f0.npy",
        "handshake/s2/f1.npy",
        "kicking/s2/f0.npy",
    ]
    assert split(reverse=False) == expected
    assert split(reverse=True) == expected


def test_nav_gesture_reader_keeps_events_after_rejected_timestamps(tmp_path):
    # (timestamp, x, y, polarity); the third event goes back in time.
    events = [
        (10, 1, 2, 0),
        (20, 3, 4, 1),
        (15, 5, 6, 0),
        (30, 7, 8, 1),
        (40, 9, 10, 0),
    ]
    dat_file = tmp_path / "sample_td.dat"
    dat_file.write_bytes(
        b"".join(
            struct.pack("Q", t | x << 32 | y << 41 | p << 49) for t, x, y, p in events
        )
    )

    timestamps, coords, polarities, _ = nav_gesture._readATIS_tddat(
        str(dat_file), orig_at_zero=False
    )

    assert timestamps.tolist() == [10, 20, 30, 40]
    assert coords.tolist() == [[1, 2], [3, 4], [7, 8], [9, 10]]
    assert polarities.tolist() == [0, 1, 1, 0]
