import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from spikingjelly.datasets import transform, utils
from spikingjelly.logger import logger


def test_link_or_copy_falls_back_only_for_windows_privilege_error(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"dataset")
    error = OSError("privilege not held")
    error.winerror = 1314

    def fail_link(*_):
        raise error

    monkeypatch.setattr(Path, "symlink_to", fail_link)
    utils._link_or_copy(source, target)
    assert target.read_bytes() == source.read_bytes()
    assert not target.is_symlink()

    error.winerror = 5
    with pytest.raises(OSError, match="privilege not held"):
        utils._link_or_copy(source, tmp_path / "other")


def _events():
    return {
        "t": np.array([0, 1, 2, 3]),
        "x": np.array([0, 0, 1, 1]),
        "y": np.array([0, 0, 1, 1]),
        "p": np.array([0, 0, 1, 1]),
    }


def _load_npz(path):
    with np.load(path) as archive:
        return dict(archive)


def test_integrate_events_segment_counts_repeated_positions_and_polarities():
    events = _events()

    frame = utils.integrate_events_segment_to_frame(
        events["x"], events["y"], events["p"], H=2, W=2
    )

    expected = np.zeros((2, 2, 2))
    expected[0, 0, 0] = 2
    expected[1, 1, 1] = 2
    assert np.array_equal(frame, expected)


def test_fixed_frame_number_preserves_all_events_and_boundaries():
    frames = utils.integrate_events_by_fixed_frames_number(
        _events(), split_by="number", frames_num=3, H=2, W=2
    )

    assert frames.shape == (3, 2, 2, 2)
    assert frames.sum() == 4
    assert np.array_equal(frames.sum(axis=(1, 2, 3)), np.array([1, 1, 2]))


def test_fixed_time_segmentation_includes_the_last_boundary():
    left, right = utils.cal_fixed_frames_number_segment_index(
        np.array([0, 1, 2, 3]), split_by="time", frames_num=2
    )

    assert np.array_equal(left, np.array([0, 1]))
    assert np.array_equal(right, np.array([1, 4]))


def test_fixed_duration_preserves_all_events():
    events = _events()
    events["t"] = events["t"] + 10

    frames = utils.integrate_events_by_fixed_duration(events, duration=2, H=2, W=2)

    assert frames.shape == (2, 2, 2, 2)
    assert frames.sum() == 4
    assert np.array_equal(frames.sum(axis=(1, 2, 3)), np.array([2, 2]))


@pytest.mark.parametrize("duration", [0, -1])
def test_fixed_duration_rejects_nonpositive_duration(duration: int) -> None:
    with pytest.raises(ValueError, match="duration must be positive"):
        utils.integrate_events_by_fixed_duration(_events(), duration, H=2, W=2)


def test_event_file_integration_writes_frames_archive(tmp_path):
    events_file = tmp_path / "events.npz"
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    np.savez(events_file, **_events())

    utils.integrate_events_file_to_frames_file_by_fixed_frames_number(
        _load_npz,
        str(events_file),
        str(output_dir),
        split_by="number",
        frames_num=2,
        H=2,
        W=2,
    )

    with np.load(output_dir / events_file.name) as archive:
        frames = archive["frames"]
    assert frames.shape == (2, 2, 2, 2)
    assert frames.sum() == 4


def test_padding_collate_and_mask_share_sequence_length_contract():
    padded, labels, lengths = utils.pad_sequence_collate(
        [(np.ones((2, 3)), 4), (np.full((4, 3), 2), 7)]
    )

    assert padded.shape == (2, 4, 3)
    assert torch.equal(labels, torch.tensor([4, 7]))
    assert torch.equal(lengths, torch.tensor([2, 4]))
    assert torch.equal(
        utils.padded_sequence_mask(lengths),
        torch.tensor(
            [
                [True, True],
                [True, True],
                [False, True],
                [False, True],
            ]
        ),
    )


def test_event_binary_loaders_decode_documented_bit_layouts(tmp_path):
    timestamp = 0x12345
    atis_file = tmp_path / "events.bin"
    atis_file.write_bytes(
        bytes([3, 4, 0x80 | (timestamp >> 16), timestamp >> 8 & 0xFF, timestamp & 0xFF])
    )

    atis = utils.load_ATIS_bin(atis_file)
    assert {key: value.tolist() for key, value in atis.items()} == {
        "t": [timestamp],
        "x": [3],
        "y": [4],
        "p": [1],
    }

    aedat_file = tmp_path / "events.aedat"
    address = (5 << 17) | (6 << 2) | (1 << 1)
    packet_header = struct.pack("HHIIIIII", 1, 0, 8, 0, 0, 1, 1, 1)
    aedat_file.write_bytes(
        b"#!END-HEADER\r\n" + packet_header + struct.pack("II", address, 17)
    )

    aedat = utils.load_aedat_v3(aedat_file)
    assert {key: value.tolist() for key, value in aedat.items()} == {
        "t": [17],
        "x": [5],
        "y": [6],
        "p": [1],
    }


def test_load_npz_frames_returns_float32(tmp_path):
    frames_file = tmp_path / "frames.npz"
    np.savez(frames_file, frames=np.arange(4, dtype=np.uint8))

    frames = utils.load_npz_frames(frames_file)

    assert frames.dtype == np.float32
    assert np.array_equal(frames, np.arange(4, dtype=np.float32))


def test_create_sub_dataset_preserves_leaf_structure_and_ratio(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    for class_name in ("a", "b"):
        class_dir = source / class_name
        class_dir.mkdir(parents=True)
        for index in range(4):
            (class_dir / f"{index}.dat").write_text(str(index))

    utils.create_sub_dataset(str(source), str(target), ratio=0.5, use_soft_link=False)

    for class_name in ("a", "b"):
        copied_files = list((target / class_name).glob("*.dat"))
        assert len(copied_files) == 2
        assert all(path.is_file() and not path.is_symlink() for path in copied_files)


def test_create_sub_dataset_soft_link_falls_back_to_copy(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    (source / "a").mkdir(parents=True)
    (source / "a" / "0.dat").write_text("0")
    error = OSError("privilege not held")
    error.winerror = 1314

    def fail_link(*_):
        raise error

    monkeypatch.setattr(Path, "symlink_to", fail_link)
    monkeypatch.setattr(utils.os, "symlink", fail_link)

    utils.create_sub_dataset(str(source), str(target), ratio=1.0, use_soft_link=True)

    copied = target / "a" / "0.dat"
    assert copied.read_text() == "0"
    assert not copied.is_symlink()


def test_create_sub_dataset_summary_reports_copies_after_link_fallback(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    (source / "a").mkdir(parents=True)
    for i in range(3):
        (source / "a" / f"{i}.dat").write_text(str(i))
    error = OSError("privilege not held")
    error.winerror = 1314

    def fail_link(*_):
        raise error

    monkeypatch.setattr(Path, "symlink_to", fail_link)
    messages = []
    logger.enable("spikingjelly")
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="DEBUG")
    try:
        utils.create_sub_dataset(
            str(source), str(tmp_path / "target"), ratio=1.0, use_soft_link=True
        )
    finally:
        logger.remove(sink)
        logger.disable("spikingjelly")

    summaries = [m for m in messages if "files in" in m]
    assert len(summaries) == 1
    assert "[0] files" in summaries[0]
    assert "linked and [3] copied" in summaries[0]


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("as_array", [np.asarray, torch.as_tensor])
def test_random_temporal_delete_preserves_type_order_and_layout(
    monkeypatch, batch_first, as_array
):
    monkeypatch.setattr(np.random, "choice", np.random.RandomState(0).choice)
    sequence = as_array(np.arange(8).reshape(4, 2))
    if batch_first:
        sequence = sequence.T

    actual = transform.random_temporal_delete(
        sequence, T_remain=2, batch_first=batch_first
    )
    expected = sequence[:, [2, 3]] if batch_first else sequence[[2, 3]]

    assert type(actual) is type(sequence)
    if isinstance(actual, torch.Tensor):
        assert torch.equal(actual, expected)
    else:
        assert np.array_equal(actual, expected)


def test_random_temporal_delete_module_uses_configured_time_layout(monkeypatch):
    monkeypatch.setattr(np.random, "choice", np.random.RandomState(0).choice)

    actual = transform.RandomTemporalDelete(T_remain=2, batch_first=True)(
        torch.arange(8).reshape(2, 4)
    )

    assert torch.equal(actual, torch.tensor([[2, 3], [6, 7]]))


def test_play_frame_and_save_as_pic_saturate_large_event_counts(tmp_path, monkeypatch):
    frames = np.zeros((1, 2, 1, 4), dtype=np.float32)
    frames[0, 0, 0] = [0, 1, 200, 256]
    expected = [0, 255, 255, 255]

    utils.play_frame(frames, save_gif_to=str(tmp_path / "frames.gif"))
    with Image.open(tmp_path / "frames.gif") as gif:
        assert np.asarray(gif.convert("RGB"))[0, :, 1].tolist() == expected

    images = []
    monkeypatch.setattr(utils.plt, "imshow", images.append)
    monkeypatch.setattr(utils.plt, "savefig", lambda *args, **kwargs: None)
    utils.save_as_pic(frames, str(tmp_path))
    assert np.asarray(images[0])[0, :, 1].tolist() == expected
