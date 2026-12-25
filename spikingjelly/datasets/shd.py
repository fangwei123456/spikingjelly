import math
import multiprocessing
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Callable, Optional, Tuple

import h5py
import numpy as np
from torchvision.datasets.folder import find_classes
from torchvision.datasets.utils import extract_archive

from ..logger import logger
from . import utils
from .base import (
    EventBuilder,
    NeuromorphicDatasetBuilder,
    NeuromorphicDatasetConfig,
    NeuromorphicDatasetFolder,
    _custom_frames_root,
)


__all__ = [
    "SHD_N_CLASSES",
    "SpikingHeidelbergDigits",
    "SSC_N_CLASSES",
    "SpikingSpeechCommands",
]

SHD_N_CLASSES = 20
SSC_N_CLASSES = 35


def _cal_fixed_frames_number_segment_index(
    events_t: np.ndarray, split_by: str, frames_num: int
) -> tuple:
    """Start and end event indices ``j_l, j_r`` of each frame for sorted ``events_t``.

    With ``split_by="time"``, frames span equal durations and each one ends where
    the next one starts, so the frames partition the events; a frame without events
    has ``j_l == j_r``.
    """
    j_l = np.zeros(shape=[frames_num], dtype=int)
    j_r = np.zeros(shape=[frames_num], dtype=int)
    N = events_t.size

    if split_by == "number":
        di = N // frames_num
        for i in range(frames_num):
            j_l[i] = i * di
            j_r[i] = j_l[i] + di
        j_r[-1] = N

    elif split_by == "time":
        dt = (
            events_t[-1] - events_t[0]
        ) / frames_num  # different from utils.cal_fixed_frames_number_segment_index
        for i in range(frames_num):
            t_l = dt * i + events_t[0]
            # Empty intervals yield j_l == j_r instead of indexing an empty mask.
            j_l[i] = np.searchsorted(events_t, t_l, side="left")

        # Each frame ends where the next one starts, so that rounding in
        # ``t_l + dt`` can neither drop an event nor count it twice.
        j_r[:-1] = j_l[1:]
        j_r[-1] = N
    else:
        raise NotImplementedError

    return j_l, j_r


def _integrate_events_segment_to_frame(
    x: np.ndarray, W: int, j_l: int = 0, j_r: int = -1
) -> np.ndarray:
    frame = np.zeros(shape=[W])
    x = x[j_l:j_r].astype(int)  # avoid overflow

    position = x
    events_number_per_pos = np.bincount(position)
    frame[np.arange(events_number_per_pos.size)] += events_number_per_pos
    return frame


def _integrate_events_by_fixed_frames_number(
    events: dict, split_by: str, frames_num: int, W: int
) -> np.ndarray:
    t, x = (events[key] for key in ("t", "x"))
    j_l, j_r = _cal_fixed_frames_number_segment_index(t, split_by, frames_num)
    frames = np.zeros([frames_num, W])
    for i in range(frames_num):
        frames[i] = _integrate_events_segment_to_frame(x, W, j_l[i], j_r[i])
    return frames


def _integrate_events_file_to_frames_file_by_fixed_frames_number(
    h5_file: h5py.File,
    i: int,
    output_dir: str,
    split_by: str,
    frames_num: int,
    W: int,
) -> None:
    events = {"t": h5_file["spikes"]["times"][i], "x": h5_file["spikes"]["units"][i]}
    label = h5_file["labels"][i]
    fname = os.path.join(output_dir, str(label), str(i))
    utils.np_savez(
        fname,
        frames=_integrate_events_by_fixed_frames_number(
            events, split_by, frames_num, W
        ),
    )
    logger.debug("Frames [{}] saved.", fname)


def _integrate_events_by_fixed_duration(
    events: dict, duration: int, W: int
) -> np.ndarray:
    x = events["x"]
    t = 1000 * events["t"]
    t = t - t[0]
    N = t.size

    # equal timestamps span no time, but the events still need one frame
    frames_num = max(1, math.ceil(t[-1] / duration))
    frames = np.zeros([frames_num, W])
    frame_index = t // duration
    left = 0

    for i in range(frames_num - 1):
        right = np.searchsorted(frame_index, i + 1, side="left")
        frames[i] = _integrate_events_segment_to_frame(x, W, left, right)
        left = right

    frames[-1] = _integrate_events_segment_to_frame(x, W, left, N)
    return frames


def _integrate_events_file_to_frames_file_by_fixed_duration(
    h5_file: h5py.File,
    i: int,
    output_dir: str,
    duration: int,
    W: int,
) -> None:
    events = {"t": h5_file["spikes"]["times"][i], "x": h5_file["spikes"]["units"][i]}
    label = h5_file["labels"][i]
    fname = os.path.join(output_dir, str(label), str(i))

    frames = _integrate_events_by_fixed_duration(events, duration, W)

    utils.np_savez(fname, frames=frames)
    logger.debug("Frames [{}] saved.", fname)


class _SHDFrameBuilder(NeuromorphicDatasetBuilder):
    def __init__(
        self,
        cfg: NeuromorphicDatasetConfig,
        raw_root: Path,
        W: int,
        dataset_name: str = "shd",
        splits: Tuple[str] = ("train", "test"),
        n_classes: int = SHD_N_CLASSES,
    ):
        super().__init__(cfg, raw_root)
        self.W = W
        self.dataset_name = dataset_name
        self.splits = splits
        self.n_classes = n_classes

    def _build_samples(self, process: Callable) -> None:
        for split in self.splits:
            processed_root = self.processed_root / split
            processed_root.mkdir()
            logger.debug("Mkdir [{}]", processed_root)
            for i in range(self.n_classes):
                processed_class_root = processed_root / str(i)
                processed_class_root.mkdir()
                logger.debug("Mkdir [{}]", processed_class_root)

            with h5py.File(
                self.raw_root / f"{self.dataset_name}_{split}.h5"
            ) as h5_file:
                tasks = (
                    (h5_file, i, processed_root) for i in range(len(h5_file["labels"]))
                )
                self._run_preprocess_tasks(process, tasks)

    def get_loader(self):
        return utils.load_npz_frames


class SHDFrameFixedNumberBuilder(_SHDFrameBuilder):
    def build_impl(self):
        self._build_samples(
            partial(
                _integrate_events_file_to_frames_file_by_fixed_frames_number,
                split_by=self.cfg.split_by,
                frames_num=self.cfg.frames_number,
                W=self.W,
            )
        )

    @property
    def processed_root(self) -> Path:
        return (
            self.cfg.root
            / f"frames_number_{self.cfg.frames_number}_split_by_{self.cfg.split_by}"
        )


class SHDFrameFixedDurationBuilder(_SHDFrameBuilder):
    def build_impl(self):
        self._build_samples(
            partial(
                _integrate_events_file_to_frames_file_by_fixed_duration,
                duration=self.cfg.duration,
                W=self.W,
            )
        )

    @property
    def processed_root(self) -> Path:
        return self.cfg.root / f"duration_{self.cfg.duration}"


class SHDFrameCustomIntegrateBuilder(_SHDFrameBuilder):
    def build_impl(self):
        def process(h5_file, sample_index, processed_root):
            self.cfg.custom_integrate_function(
                h5_file, sample_index, processed_root, self.W
            )

        self._build_samples(process)

    @property
    def processed_root(self) -> Path:
        return _custom_frames_root(self.cfg)


def _find_frame_classes(
    directory: str | Path, n_classes: int
) -> tuple[list[str], dict[str, int]]:
    classes, _ = find_classes(directory)
    class_to_idx = {str(i): i for i in range(n_classes)}
    found = set(classes)
    expected = class_to_idx.keys()
    if found != expected:
        raise ValueError(
            f"Expected class directories 0 to {n_classes - 1} in {directory}. "
            f"Missing: {sorted(expected - found)}. Unexpected: {sorted(found - expected)}."
        )

    warnings.warn(
        "SHD/SSC frame labels now match the original HDF5 labels. "
        "Remap outputs of checkpoints trained with the old frame labels before "
        "evaluation or accuracy may be incorrect. Standard frame caches remain valid. "
        "See https://spikingjelly.readthedocs.io/zh_CN/latest/APIs/"
        "spikingjelly.datasets.shd.html#shd-frame-labels",
        UserWarning,
        stacklevel=2,
    )
    return list(class_to_idx), class_to_idx


class SpikingHeidelbergDigits(NeuromorphicDatasetFolder):
    def __init__(
        self,
        root: str,
        train: bool = True,
        data_type: str = "event",
        frames_number: Optional[int] = None,
        split_by: Optional[str] = None,
        duration: Optional[int] = None,
        custom_integrate_function: Optional[Callable] = None,
        custom_integrated_frames_dir_name: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SpikingHeidelbergDigits.__init__-cn>` | :ref:`English <SpikingHeidelbergDigits.__init__-en>`

        ----

        .. _SpikingHeidelbergDigits.__init__-cn:

        * **中文**

        Spiking Heidelberg Digits (SHD) 数据集，由 `The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks <https://doi.org/10.1109/TNNLS.2020.3044364>`_ 提出。

        有关参数信息的更多详细信息，请参考 :class:`NeuromorphicDatasetFolder <spikingjelly.datasets.base.NeuromorphicDatasetFolder>`

        .. warning::

            帧模式现使用 HDF5 原始标签。直接评估按旧帧标签训练的模型可能得到错误的准确率。
            请先 :ref:`重排模型输出 <shd-frame-labels>`。每个划分的类别目录恰好为
            ``0`` 至 ``19`` 时，可直接复用已有帧缓存。

        :param root: 数据集的根路径
        :type root: str
        :param train: 是否使用训练集
        :type train: bool
        :param data_type: ``"event"`` 或 ``"frame"``
        :type data_type: str
        :param frames_number: 积分帧的数量
        :type frames_number: Optional[int]
        :param split_by: ``"time"`` 或 ``"number"``
        :type split_by: Optional[str]
        :param duration: 每帧的时间时长
        :type duration: Optional[int]
        :param custom_integrate_function: 用户自定义积分函数
        :type custom_integrate_function: Optional[Callable]
        :param custom_integrated_frames_dir_name: 自定义积分帧目录名
        :type custom_integrated_frames_dir_name: Optional[str]
        :param transform: 数据变换
        :type transform: Optional[Callable]
        :param target_transform: 标签变换
        :type target_transform: Optional[Callable]

        :raises FileNotFoundError: 帧模式下没有类别目录，或某个类别没有有效样本。
        :raises ValueError: 帧模式下，已有类别子目录名不是完整的 ``0`` 至 ``19``。

        .. note::

            与 SpikingJelly 中的其他数据集不同，SHD 是一个神经形态音频数据集。

            #. 此数据集中的事件格式为 ``(x, t)`` 而不是 ``(x, y, t, p)``。
            #. 原始数据集通过符号链接引用解析后的数据集；Windows 缺少符号链接权限时复制文件。原始数据集由两个 ``.h5`` 文件组成，而不是一系列 ``.npz`` 文件。
            #. 当 ``data_type == "event"`` 时，将绕过 ``DatasetFolder`` 的数据加载过程。否则，将以 ``Dataset`` 样式加载数据。

        ----

        .. _SpikingHeidelbergDigits.__init__-en:

        * **English**

        The Spiking Heidelberg Digits (SHD) dataset, which is proposed by
        `The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks <https://doi.org/10.1109/TNNLS.2020.3044364>`_.

        Refer to :class:`NeuromorphicDatasetFolder <spikingjelly.datasets.base.NeuromorphicDatasetFolder>` for more details about params information.

        .. warning::

            Frame mode now uses the original HDF5 labels. For checkpoints trained
            with the old frame labels, :ref:`remap the outputs <shd-frame-labels>`
            before evaluation to avoid incorrect accuracy. Reuse frame caches when
            each split contains exactly the class directories ``0`` through ``19``.

        :param root: Root directory of the dataset
        :type root: str
        :param train: Whether to use training set or test set
        :type train: bool
        :param data_type: ``"event"`` or ``"frame"``
        :type data_type: str
        :param frames_number: Number of frames to integrate
        :type frames_number: Optional[int]
        :param split_by: ``"time"`` or ``"number"``
        :type split_by: Optional[str]
        :param duration: Time duration per frame
        :type duration: Optional[int]
        :param custom_integrate_function: User-defined integrate function
        :type custom_integrate_function: Optional[Callable]
        :param custom_integrated_frames_dir_name: Custom frames directory name
        :type custom_integrated_frames_dir_name: Optional[str]
        :param transform: Transform function
        :type transform: Optional[Callable]
        :param target_transform: Target transform function
        :type target_transform: Optional[Callable]

        :raises FileNotFoundError: In frame mode, no class directories exist or
            a class has no valid samples.
        :raises ValueError: In frame mode, the existing class directories do not match
            the full range from ``0`` through ``19``.

        .. note::

            Unlike other datasets in SpikingJelly, SHD is a neuromorphic audio dataset.

            #. Events in this dataset are in the format of ``(x, t)`` rather than ``(x, y, t, p)``.
            #. The raw dataset links to the extracted files, or copies them if Windows denies symbolic-link privileges. It consists of two ``.h5`` files instead of a series of ``.npz`` files.
            #. When ``data_type == "event"``, the data loading procedure of ``DatasetFolder`` will be bypassed. Instead, data will be loaded in ``Dataset`` style.
        """
        if train is None:
            raise ValueError("`train` must be `True` or `False`")

        self.cfg = NeuromorphicDatasetConfig(
            root=Path(root),
            train=train,
            data_type=data_type,
            frames_number=frames_number,
            split_by=split_by,
            duration=duration,
            custom_integrate_function=custom_integrate_function,
            custom_integrated_frames_dir_name=custom_integrated_frames_dir_name,
            transform=transform,
            target_transform=target_transform,
        )

        self.prepare_raw_dataset()
        builder = self.get_dataset_builder()
        self.processed_root, loader = builder.build()

        split_root = self.processed_root / ("train" if self.cfg.train else "test")

        if data_type == "event":  # init as Dataset
            self.transform = transform
            self.target_transform = target_transform
        else:  # init as DatasetFolder
            super(NeuromorphicDatasetFolder, self).__init__(
                root=split_root,
                loader=loader,
                extensions=self.get_extensions(),
                transform=self.cfg.transform,
                target_transform=self.cfg.target_transform,
            )

    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        r"""
        **API Language** - :ref:`中文 <SHD-find-classes-cn>` | :ref:`English <SHD-find-classes-en>`

        ----

        .. _SHD-find-classes-cn:

        * **中文**

        按 HDF5 标签的数值顺序列出 SHD 帧类别。

        :param directory: 单个数据划分的帧目录。
        :type directory: str | Path
        :return: 类别目录名列表及目录名到原始整数标签的映射。
        :rtype: tuple[list[str], dict[str, int]]
        :raises FileNotFoundError: 找不到类别目录。
        :raises ValueError: 已有类别目录名集合与 ``0`` 至 ``19`` 不符。

        ----

        .. _SHD-find-classes-en:

        * **English**

        List SHD frame classes in numeric HDF5 label order.

        :param directory: Frame directory for one split.
        :type directory: str | Path
        :return: Class names and a mapping from each name to its original integer label.
        :rtype: tuple[list[str], dict[str, int]]
        :raises FileNotFoundError: No class directories were found.
        :raises ValueError: Existing class directories do not match ``0`` through ``19``.
        """
        return _find_frame_classes(directory, SHD_N_CLASSES)

    @property
    def raw_root(self) -> Path:
        """
        ``root / "events_h5"``
        """
        return self.cfg.root / "events_h5"

    def get_dataset_builder(self):
        if self.cfg.data_type == "event":
            # prepare for manual __getitem__
            self.h5_file_path = self.raw_root / (
                "shd_train.h5" if self.cfg.train else "shd_test.h5"
            )
            self.h5_file = None
            self.h5_file_pid = None
            with h5py.File(self.h5_file_path) as h5_file:
                self.length = len(h5_file["labels"])
            return EventBuilder(self.cfg, self.raw_root)

        _, W = self.get_H_W()
        if self.cfg.frames_number is not None:
            return SHDFrameFixedNumberBuilder(self.cfg, self.raw_root, W)
        if self.cfg.duration is not None:
            return SHDFrameFixedDurationBuilder(self.cfg, self.raw_root, W)
        return SHDFrameCustomIntegrateBuilder(self.cfg, self.raw_root, W)

    @classmethod
    def get_H_W(cls) -> Tuple:
        """
        :return: ``(None, 700)`` (i.e., 700 channels)
        :rtype: Tuple[None, int]
        """
        return None, 700

    @classmethod
    def resource_url_md5(cls) -> list:
        return [
            (
                "shd_train.h5.zip",
                "https://zenkelab.org/datasets/shd_train.h5.zip",
                "f3252aeb598ac776c1b526422d90eecb",
            ),
            (
                "shd_test.h5.zip",
                "https://zenkelab.org/datasets/shd_test.h5.zip",
                "1503a5064faa34311c398fb0a1ed0a6f",
            ),
        ]

    @classmethod
    def downloadable(cls) -> bool:
        """
        :return: ``True``
        :rtype: bool
        """
        return True

    @classmethod
    def extract_downloaded_files(cls, download_root: Path, extract_root: Path):
        with ThreadPoolExecutor(max_workers=min(multiprocessing.cpu_count(), 2)) as tpe:
            futures = []
            for zip_file in download_root.iterdir():
                logger.debug("Extract [{}] to [{}].", zip_file, extract_root)
                futures.append(tpe.submit(extract_archive, zip_file, extract_root))

            for future in futures:
                future.result()

    @classmethod
    def create_raw_from_extracted(cls, extract_root: Path, raw_root: Path):
        for f in extract_root.iterdir():
            target = raw_root / f.name
            if target.exists():
                continue
            utils._link_or_copy(f, target)

    def __len__(self):
        if self.cfg.data_type == "event":
            return self.length
        return super().__len__()

    def __getitem__(self, index):
        if self.cfg.data_type != "event":
            return super().__getitem__(index)

        if self.h5_file_pid != os.getpid():
            if self.h5_file is not None:
                self.h5_file.close()
            self.h5_file = h5py.File(self.h5_file_path)
            self.h5_file_pid = os.getpid()
        events = {
            "t": self.h5_file["spikes"]["times"][index],
            "x": self.h5_file["spikes"]["units"][index],
        }
        label = self.h5_file["labels"][index]
        if self.transform is not None:
            events = self.transform(events)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return events, label

    def __getstate__(self):
        state = self.__dict__.copy()
        state["h5_file"] = None
        state["h5_file_pid"] = None
        return state


class SpikingSpeechCommands(NeuromorphicDatasetFolder):
    def __init__(
        self,
        root: str,
        split: str = "train",  # 'train' | 'valid' | 'test'
        data_type: str = "event",
        frames_number: Optional[int] = None,
        split_by: Optional[str] = None,
        duration: Optional[int] = None,
        custom_integrate_function: Optional[Callable] = None,
        custom_integrated_frames_dir_name: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SpikingSpeechCommands.__init__-cn>` | :ref:`English <SpikingSpeechCommands.__init__-en>`

        ----

        .. _SpikingSpeechCommands.__init__-cn:

        * **中文**

        Spiking Speech Commands (SSC) 数据集，由 `The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks <https://doi.org/10.1109/TNNLS.2020.3044364>`_ 提出。

        有关参数信息的更多详细信息，请参考 :class:`NeuromorphicDatasetFolder <spikingjelly.datasets.base.NeuromorphicDatasetFolder>`

        .. warning::

            帧模式现使用 HDF5 原始标签。直接评估按旧帧标签训练的模型可能得到错误的准确率。
            请先 :ref:`重排模型输出 <shd-frame-labels>`。每个划分的类别目录恰好为
            ``0`` 至 ``34`` 时，可直接复用已有帧缓存。

        :param root: 数据集的根路径
        :type root: str
        :param split: "train"、"valid" 或 "test"
        :type split: str
        :param data_type: ``"event"`` 或 ``"frame"``
        :type data_type: str
        :param frames_number: 积分帧的数量
        :type frames_number: Optional[int]
        :param split_by: ``"time"`` 或 ``"number"``
        :type split_by: Optional[str]
        :param duration: 每帧的时间时长
        :type duration: Optional[int]
        :param custom_integrate_function: 用户自定义积分函数
        :type custom_integrate_function: Optional[Callable]
        :param custom_integrated_frames_dir_name: 自定义积分帧目录名
        :type custom_integrated_frames_dir_name: Optional[str]
        :param transform: 数据变换
        :type transform: Optional[Callable]
        :param target_transform: 标签变换
        :type target_transform: Optional[Callable]

        :raises ValueError: 帧模式下，已有类别子目录名不是完整的 ``0`` 至 ``34``。

        .. note::

            与 SpikingJelly 中的其他数据集不同，SSC 是一个神经形态音频数据集。

            #. 此数据集中的事件格式为 ``(x, t)`` 而不是 ``(x, y, t, p)``。
            #. 原始数据集通过符号链接引用解析后的数据集；Windows 缺少符号链接权限时复制文件。原始数据集由三个 ``.h5`` 文件组成，而不是一系列 ``.npz`` 文件。
            #. 当 ``data_type == "event"`` 时，将绕过 ``DatasetFolder`` 的数据加载过程。否则，将以 ``Dataset`` 样式加载数据。

        :raises FileNotFoundError: 若 ``root`` 下已存在的 ``events_h5`` 缺少所需的
            ``ssc_*.h5`` 文件（例如由 :class:`SpikingHeidelbergDigits` 或旧版本在同一
            ``root`` 下准备），则抛出该异常。两个数据集使用相同的 ``download``、
            ``extract``、``events_h5`` 及帧目录名称，请为 SSC 使用单独的空 ``root``。
            帧模式下没有类别目录，或某个类别没有有效样本时，也会抛出该异常。

        ----

        .. _SpikingSpeechCommands.__init__-en:

        * **English**

        The Spiking Speech Commands (SSC) dataset, which is proposed by
        `The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks <https://doi.org/10.1109/TNNLS.2020.3044364>`_.

        Refer to :class:`NeuromorphicDatasetFolder <spikingjelly.datasets.base.NeuromorphicDatasetFolder>` for more details about params information.

        .. warning::

            Frame mode now uses the original HDF5 labels. For checkpoints trained
            with the old frame labels, :ref:`remap the outputs <shd-frame-labels>`
            before evaluation to avoid incorrect accuracy. Reuse frame caches when
            each split contains exactly the class directories ``0`` through ``34``.

        :param root: Root directory of the dataset
        :type root: str
        :param split: "train", "valid", or "test"
        :type split: str
        :param data_type: ``"event"`` or ``"frame"``
        :type data_type: str
        :param frames_number: Number of frames to integrate
        :type frames_number: Optional[int]
        :param split_by: ``"time"`` or ``"number"``
        :type split_by: Optional[str]
        :param duration: Time duration per frame
        :type duration: Optional[int]
        :param custom_integrate_function: User-defined integrate function
        :type custom_integrate_function: Optional[Callable]
        :param custom_integrated_frames_dir_name: Custom frames directory name
        :type custom_integrated_frames_dir_name: Optional[str]
        :param transform: Transform function
        :type transform: Optional[Callable]
        :param target_transform: Target transform function
        :type target_transform: Optional[Callable]
        :raises FileNotFoundError: If the existing ``events_h5`` under ``root``
            lacks the ``ssc_*.h5`` files that are needed, for example because it
            was prepared by :class:`SpikingHeidelbergDigits` or by an earlier
            version in the same ``root``. Both datasets use the same ``download``,
            ``extract``, ``events_h5`` and frame directory names, so use a
            separate, empty ``root`` for SSC. In frame mode this also occurs if
            no class directories exist or a class has no valid samples.

        :raises ValueError: In frame mode, the existing class directories do not match
            the full range from ``0`` through ``34``.

        .. note::

            Unlike other datasets in SpikingJelly, SSC is a neuromorphic audio dataset.

            #. Events in this dataset are in the format of ``(x, t)`` rather than ``(x, y, t, p)``.
            #. The raw dataset links to the extracted files, or copies them if Windows denies symbolic-link privileges. It consists of three ``.h5`` files instead of a series of ``.npz`` files.
            #. When ``data_type == "event"``, the data loading procedure of ``DatasetFolder`` will be bypassed. Instead, data will be loaded in ``Dataset`` style.
        """
        self.splits = ("train", "valid", "test")
        if split not in self.splits:
            raise ValueError(f"Invalid split: {split}; valid splits are {self.splits}")
        self.split = split

        self.cfg = NeuromorphicDatasetConfig(
            root=Path(root),
            train=None,
            data_type=data_type,
            frames_number=frames_number,
            split_by=split_by,
            duration=duration,
            custom_integrate_function=custom_integrate_function,
            custom_integrated_frames_dir_name=custom_integrated_frames_dir_name,
            transform=transform,
            target_transform=target_transform,
        )

        self.prepare_raw_dataset()
        builder = self.get_dataset_builder()
        if data_type != "event" and not builder.processed_root.exists():
            self._check_raw_files(self.splits)
        self.processed_root, loader = builder.build()

        split_root = self.get_root_when_train_is_none(self.processed_root)

        if data_type == "event":  # init as Dataset
            self.transform = transform
            self.target_transform = target_transform
        else:  # init as DatasetFolder
            super(NeuromorphicDatasetFolder, self).__init__(
                root=split_root,
                loader=loader,
                extensions=self.get_extensions(),
                transform=self.cfg.transform,
                target_transform=self.cfg.target_transform,
            )

    def get_root_when_train_is_none(self, _root: Path):
        return _root / self.split

    def _check_raw_files(self, splits: tuple[str, ...]) -> None:
        # SpikingHeidelbergDigits uses the same ``download``, ``extract``,
        # ``events_h5`` and frame directory names, and an existing ``events_h5`` is
        # reused as is, so a root prepared by SHD or by an earlier version lacks
        # the SSC files. Only a separate root avoids mixing the two datasets.
        missing = [f"ssc_{s}.h5" for s in splits]
        missing = [name for name in missing if not (self.raw_root / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"{', '.join(missing)} not found in the existing [{self.raw_root}], "
                "which may have been prepared by SpikingHeidelbergDigits or by an "
                "earlier SpikingJelly version. Use a separate, empty root for "
                "SpikingSpeechCommands: both datasets use the same download, "
                "extract, events_h5 and frame directory names."
            )

    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        r"""
        **API Language** - :ref:`中文 <SSC-find-classes-cn>` | :ref:`English <SSC-find-classes-en>`

        ----

        .. _SSC-find-classes-cn:

        * **中文**

        按 HDF5 标签的数值顺序列出 SSC 帧类别。

        :param directory: 单个数据划分的帧目录。
        :type directory: str | Path
        :return: 类别目录名列表及目录名到原始整数标签的映射。
        :rtype: tuple[list[str], dict[str, int]]
        :raises FileNotFoundError: 找不到类别目录。
        :raises ValueError: 已有类别目录名集合与 ``0`` 至 ``34`` 不符。

        ----

        .. _SSC-find-classes-en:

        * **English**

        List SSC frame classes in numeric HDF5 label order.

        :param directory: Frame directory for one split.
        :type directory: str | Path
        :return: Class names and a mapping from each name to its original integer label.
        :rtype: tuple[list[str], dict[str, int]]
        :raises FileNotFoundError: No class directories were found.
        :raises ValueError: Existing class directories do not match ``0`` through ``34``.
        """
        return _find_frame_classes(directory, SSC_N_CLASSES)

    @property
    def raw_root(self) -> Path:
        """
        ``root / "events_h5"``
        """
        return self.cfg.root / "events_h5"

    def get_dataset_builder(self):
        if self.cfg.data_type == "event":
            # prepare for manual __getitem__
            self._check_raw_files((self.split,))
            self.h5_file_path = self.raw_root / f"ssc_{self.split}.h5"
            self.h5_file = None
            self.h5_file_pid = None
            with h5py.File(self.h5_file_path) as h5_file:
                self.length = len(h5_file["labels"])
            return EventBuilder(self.cfg, self.raw_root)

        _, W = self.get_H_W()
        if self.cfg.frames_number is not None:
            return SHDFrameFixedNumberBuilder(
                self.cfg,
                self.raw_root,
                W,
                dataset_name="ssc",
                splits=self.splits,
                n_classes=SSC_N_CLASSES,
            )
        if self.cfg.duration is not None:
            return SHDFrameFixedDurationBuilder(
                self.cfg,
                self.raw_root,
                W,
                dataset_name="ssc",
                splits=self.splits,
                n_classes=SSC_N_CLASSES,
            )
        return SHDFrameCustomIntegrateBuilder(
            self.cfg,
            self.raw_root,
            W,
            dataset_name="ssc",
            splits=self.splits,
            n_classes=SSC_N_CLASSES,
        )

    @classmethod
    def get_H_W(cls) -> Tuple:
        """
        :return: ``(None, 700)`` (i.e., 700 channels)
        :rtype: Tuple[None, int]
        """
        return None, 700

    @classmethod
    def resource_url_md5(cls) -> list:
        return [
            (
                "ssc_train.h5.zip",
                "https://zenkelab.org/datasets/ssc/ssc_train.h5.zip",
                "d102be95e7144fcc0553d1f45ba94170",
            ),
            (
                "ssc_valid.h5.zip",
                "https://zenkelab.org/datasets/ssc/ssc_valid.h5.zip",
                "b4eee3516a4a90dd0c71a6ac23a8ae43",
            ),
            (
                "ssc_test.h5.zip",
                "https://zenkelab.org/datasets/ssc/ssc_test.h5.zip",
                "a35ff1e9cffdd02a20eb850c17c37748",
            ),
        ]

    @classmethod
    def downloadable(cls) -> bool:
        """
        :return: ``True``
        :rtype: bool
        """
        return True

    @classmethod
    def extract_downloaded_files(cls, download_root: Path, extract_root: Path):
        with ThreadPoolExecutor(max_workers=min(multiprocessing.cpu_count(), 2)) as tpe:
            futures = []
            for zip_file in download_root.iterdir():
                logger.debug("Extract [{}] to [{}].", zip_file, extract_root)
                futures.append(tpe.submit(extract_archive, zip_file, extract_root))

            for future in futures:
                future.result()

    @classmethod
    def create_raw_from_extracted(cls, extract_root: Path, raw_root: Path):
        for f in extract_root.iterdir():
            target = raw_root / f.name
            if target.exists():
                continue
            utils._link_or_copy(f, target)

    def __len__(self):
        if self.cfg.data_type == "event":
            return self.length
        return super().__len__()

    def __getitem__(self, index):
        if self.cfg.data_type != "event":
            return super().__getitem__(index)

        if self.h5_file_pid != os.getpid():
            if self.h5_file is not None:
                self.h5_file.close()
            self.h5_file = h5py.File(self.h5_file_path)
            self.h5_file_pid = os.getpid()
        events = {
            "t": self.h5_file["spikes"]["times"][index],
            "x": self.h5_file["spikes"]["units"][index],
        }
        label = self.h5_file["labels"][index]
        if self.transform is not None:
            events = self.transform(events)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return events, label

    def __getstate__(self):
        state = self.__dict__.copy()
        state["h5_file"] = None
        state["h5_file_pid"] = None
        return state
