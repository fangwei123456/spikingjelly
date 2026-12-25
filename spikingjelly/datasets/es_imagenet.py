import os
import time
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np

from spikingjelly.logger import logger

from . import utils
from .base import (
    EventBuilder,
    FrameCustomIntegrateBuilder,
    FrameFixedDurationBuilder,
    FrameFixedNumberBuilder,
    NeuromorphicDatasetFolder,
)


__all__ = ["ESImageNet"]


def _load_events(fname: Union[str, Path]):
    with np.load(fname) as events:
        e_pos = events["pos"]
        e_neg = events["neg"]
    e_pos = np.hstack((e_pos, np.ones((e_pos.shape[0], 1))))
    e_neg = np.hstack((e_neg, np.zeros((e_neg.shape[0], 1))))
    events = np.vstack((e_pos, e_neg))  # shape = [N, 4], N * (x, y, t, p)
    idx = np.argsort(events[:, 2])
    events = events[idx]
    return {"x": events[:, 1], "y": events[:, 0], "t": events[:, 2], "p": events[:, 3]}


class ESImageNetEventBuilder(EventBuilder):
    def get_loader(self) -> Callable:
        return _load_events


class ESImageNetFrameFixedNumberBuilder(FrameFixedNumberBuilder):
    _event_loader = staticmethod(_load_events)


class ESImageNetFrameFixedDurationBuilder(FrameFixedDurationBuilder):
    _event_loader = staticmethod(_load_events)


class ESImageNetFrameCustomIntegrateBuilder(FrameCustomIntegrateBuilder):
    _event_loader = staticmethod(_load_events)


class ESImageNet(NeuromorphicDatasetFolder):
    def __init__(
        self,
        root: Union[str, Path],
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
        **API Language** - :ref:`中文 <ESImageNet.__init__-cn>` | :ref:`English <ESImageNet.__init__-en>`

        ----

        .. _ESImageNet.__init__-cn:

        * **中文**

        ES-ImageNet 数据集，见 `ES-ImageNet: A Million Event-Stream Classification
        Dataset for Spiking Neural Networks
        <https://www.frontiersin.org/articles/10.3389/fnins.2021.726582/full>`__。

        默认安装的 ``rars`` 可直接解压 25 个 RAR 分卷。若已手动解压，请保留
        ``root/download/`` 中的分卷，并确保 ``root/extract/ES-imagenet-0.18/``
        中有完整的 ``train/``、``val/`` 和 ``vallabel.txt``。

        时间戳 ``t`` 是 1 到 8 的步号，跨度最多为 7。按时间分成 8 帧或更多帧时，
        帧宽会向下取整为零。若要保留原始 8 步（包括空步），可用
        ``custom_integrate_function`` 以 ``t.astype(int) - 1`` 为帧索引。其他约束见
        :class:`~spikingjelly.datasets.base.NeuromorphicDatasetFolder`。

        :param root: 数据集的根路径
        :type root: Union[str, Path]
        :param train: ``True`` （默认）使用训练集，``False`` 使用测试集。
        :type train: bool
        :param data_type: ``"event"`` （默认）返回事件，``"frame"`` 返回帧。
        :type data_type: str
        :param frames_number: 固定帧数。默认 ``None`` 表示不指定帧数。
        :type frames_number: Optional[int]
        :param split_by: 固定帧数时须指定 ``"time"`` 或 ``"number"``。
            后者可能拆分同一步的事件。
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
        :raises ValueError: ``train`` 为 ``None``，或帧模式下按时间分成至少 8 帧。
            在准备数据或读取缓存前检查此限制。

        ----

        .. _ESImageNet.__init__-en:

        * **English**

        The ES-ImageNet dataset was introduced in `ES-ImageNet: A Million Event-Stream
        Classification Dataset for Spiking Neural Networks
        <https://www.frontiersin.org/articles/10.3389/fnins.2021.726582/full>`__.

        SpikingJelly installs ``rars`` to extract the 25 RAR volumes automatically.
        For manual extraction, keep the volumes in ``root/download/`` and place the
        complete ``train/`` and ``val/`` directories and ``vallabel.txt`` under
        ``root/extract/ES-imagenet-0.18/``.

        Timestamps ``t`` are step indices from 1 to 8, so the span is at most 7.
        Splitting by time into eight or more frames would round the frame width
        down to zero. To keep all eight steps, including empty ones, use
        ``custom_integrate_function`` with ``t.astype(int) - 1`` as frame indices. See
        :class:`~spikingjelly.datasets.base.NeuromorphicDatasetFolder` for other
        parameter constraints.

        :param root: Root directory of the dataset
        :type root: Union[str, Path]
        :param train: ``True`` (default) for training, ``False`` for testing.
        :type train: bool
        :param data_type: Return events (``"event"``, default) or frames (``"frame"``).
        :type data_type: str
        :param frames_number: Fixed frame count. The default ``None`` leaves it unset.
        :type frames_number: Optional[int]
        :param split_by: A fixed frame count requires ``"time"`` or ``"number"``.
            The latter may split events from the same step across frames.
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
        :raises ValueError: If ``train`` is ``None`` or frame mode requests at least
            eight frames by time. Checked before data preparation or cache access.
        """
        if train is None:
            raise ValueError(
                "The argument `train` must be specified as a boolean value."
            )
        if (
            data_type == "frame"
            and isinstance(frames_number, int)
            and frames_number >= 8
            and duration is None
            and custom_integrate_function is None
            and split_by == "time"
        ):
            raise ValueError(
                "ESImageNet timestamps are step indices from 1 to 8. "
                'With split_by="time", frames_number >= 8 would put all events '
                "in the last frame. Use custom_integrate_function to keep all steps."
            )
        super().__init__(
            root,
            train,
            data_type,
            frames_number,
            split_by,
            duration,
            custom_integrate_function,
            custom_integrated_frames_dir_name,
            transform,
            target_transform,
        )

    def get_dataset_builder(self):
        if self.cfg.data_type == "event":
            return ESImageNetEventBuilder(self.cfg, self.raw_root)

        H, W = self.get_H_W()
        if self.cfg.frames_number is not None:
            return ESImageNetFrameFixedNumberBuilder(self.cfg, self.raw_root, H, W)
        if self.cfg.duration is not None:
            return ESImageNetFrameFixedDurationBuilder(self.cfg, self.raw_root, H, W)
        return ESImageNetFrameCustomIntegrateBuilder(self.cfg, self.raw_root, H, W)

    @classmethod
    def get_H_W(cls) -> Tuple:
        """
        :return: ``(256, 256)``
        :rtype: Tuple[int, int]
        """
        return 256, 256

    @classmethod
    def resource_url_md5(cls) -> list:
        urls = [
            (
                "ES-imagenet-0.18.part01.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part01.rar&dl=1",
                "900bdd57b5641f7d81cd4620283fef76",
            ),
            (
                "ES-imagenet-0.18.part02.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part02.rar&dl=1",
                "5982532009e863a8f4e18e793314c54b",
            ),
            (
                "ES-imagenet-0.18.part03.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part03.rar&dl=1",
                "8f408c1f5a1d4604e48d0d062a8289a0",
            ),
            (
                "ES-imagenet-0.18.part04.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part04.rar&dl=1",
                "5c5b5cf0a55954eb639964e3da510097",
            ),
            (
                "ES-imagenet-0.18.part05.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part05.rar&dl=1",
                "51feb661b4c9fa87860b63e76b914673",
            ),
            (
                "ES-imagenet-0.18.part06.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part06.rar&dl=1",
                "fcd007a2b17b7c13f338734c53f6db31",
            ),
            (
                "ES-imagenet-0.18.part07.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part07.rar&dl=1",
                "d3e74b96d9c5df15714bbc3abcd329fc",
            ),
            (
                "ES-imagenet-0.18.part08.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part08.rar&dl=1",
                "65b9cf7fa63e18d2e7d92ff45a42a5e5",
            ),
            (
                "ES-imagenet-0.18.part09.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part09.rar&dl=1",
                "241c9a37a83ff9efd305fe46d012211e",
            ),
            (
                "ES-imagenet-0.18.part10.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part10.rar&dl=1",
                "ceee96971008e30d0cdc34086c49fd75",
            ),
            (
                "ES-imagenet-0.18.part11.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part11.rar&dl=1",
                "4fbfefbe6e48758fbb72427c81f119cf",
            ),
            (
                "ES-imagenet-0.18.part12.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part12.rar&dl=1",
                "c8cc163be4e5f6451201dccbded4ec24",
            ),
            (
                "ES-imagenet-0.18.part13.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part13.rar&dl=1",
                "08c9dff32f6b42c49ef7cd78e37c728e",
            ),
            (
                "ES-imagenet-0.18.part14.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part14.rar&dl=1",
                "43aa157dc5bd5fcea81315a46e0322cf",
            ),
            (
                "ES-imagenet-0.18.part15.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part15.rar&dl=1",
                "480a69b050f465ef01efcc44ae29f7df",
            ),
            (
                "ES-imagenet-0.18.part16.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part16.rar&dl=1",
                "11abd24d92b93e7f85acd63abd4a18ab",
            ),
            (
                "ES-imagenet-0.18.part17.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part17.rar&dl=1",
                "3891486a6862c63a325c5f16cd01fdd1",
            ),
            (
                "ES-imagenet-0.18.part18.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part18.rar&dl=1",
                "cf8bb0525b514f411bca9d7c2d681f7c",
            ),
            (
                "ES-imagenet-0.18.part19.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part19.rar&dl=1",
                "3766bc35572ccacc03f0f293c571d0ae",
            ),
            (
                "ES-imagenet-0.18.part20.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part20.rar&dl=1",
                "bf73a5e338644122220e41da7b5630e6",
            ),
            (
                "ES-imagenet-0.18.part21.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part21.rar&dl=1",
                "564de4a2609cbb0bb67ffa1bc51f2487",
            ),
            (
                "ES-imagenet-0.18.part22.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part22.rar&dl=1",
                "60a9e52db1acadfccc9a9809073f0b04",
            ),
            (
                "ES-imagenet-0.18.part23.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part23.rar&dl=1",
                "373b5484826d40d7ec35f0e1605cb6ea",
            ),
            (
                "ES-imagenet-0.18.part24.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part24.rar&dl=1",
                "a50612e889b20f99cc7b2725dfd72e9e",
            ),
            (
                "ES-imagenet-0.18.part25.rar",
                "https://cloud.tsinghua.edu.cn/d/94873ab4ec2a4eb497b3/files/?p=%2FES-imagenet-0.18.part25.rar&dl=1",
                "0802ccdeb0cff29237faf55164524101",
            ),
        ]
        return urls

    @classmethod
    def downloadable(cls) -> bool:
        """
        :return: ``True``
        :rtype: bool
        """
        return True

    @classmethod
    def extract_downloaded_files(cls, download_root: Path, extract_root: Path) -> None:
        r"""
        **API Language** - :ref:`中文 <ESImageNet-extract-cn>` | :ref:`English <ESImageNet-extract-en>`

        ----

        .. _ESImageNet-extract-cn:

        * **中文**

        用 ``rars`` 从第一卷开始解压 ES-ImageNet，保留压缩包中的目录结构。

        :param download_root: 包含全部 25 个 RAR 分卷的目录。
        :type download_root: pathlib.Path
        :param extract_root: 解压目标目录。
        :type extract_root: pathlib.Path
        :raises rars.Error: 分卷损坏或缺少后续分卷。
        :raises OSError: 无法打开第一卷或写入文件。

        ----

        .. _ESImageNet-extract-en:

        * **English**

        Extract ES-ImageNet from the first volume with ``rars``, preserving
        the directory structure inside the archive.

        :param download_root: Directory containing all 25 RAR volumes.
        :type download_root: pathlib.Path
        :param extract_root: Destination directory.
        :type extract_root: pathlib.Path
        :raises rars.Error: If a volume is damaged or a later volume is missing.
        :raises OSError: If the first volume cannot be opened or a file cannot be written.
        """
        import rars

        first_volume = download_root / "ES-imagenet-0.18.part01.rar"
        logger.info("Extract [{}] to [{}].", first_volume, extract_root)
        with rars.RarFile(first_volume) as archive:
            archive.extractall(extract_root)

    @classmethod
    def create_raw_from_extracted(cls, extract_root: Path, raw_root: Path):
        t_ckp = time.time()
        train_dir = raw_root / "train"
        source_train_dir = extract_root / "ES-imagenet-0.18" / "train"
        train_dir.mkdir()
        logger.info("Mkdir [{}].", train_dir)
        utils.create_same_directory_structure(source_train_dir, train_dir)
        for class_dir in os.listdir(source_train_dir):
            source_dir = source_train_dir / class_dir
            target_dir = train_dir / class_dir
            logger.info("Prepare files from [{}] to [{}].", source_dir, target_dir)
            for sample in os.listdir(source_dir):
                source_file = source_dir / sample
                target_file = target_dir / sample
                utils._link_or_copy(source_file, target_file)

        val_txt_path = extract_root / "ES-imagenet-0.18" / "vallabel.txt"
        val_label = np.loadtxt(val_txt_path, delimiter=" ", usecols=(1,), dtype=int)
        val_fname = np.loadtxt(val_txt_path, delimiter=" ", usecols=(0,), dtype=str)
        source_dir = extract_root / "ES-imagenet-0.18" / "val"
        target_dir = raw_root / "test"
        target_dir.mkdir()
        logger.info("Mkdir [{}].", target_dir)
        utils.create_same_directory_structure(source_train_dir, target_dir)

        for fname, label in zip(val_fname, val_label, strict=True):
            source_file = source_dir / fname
            target_file = target_dir / f"class{label}" / f"{fname}"
            utils._link_or_copy(source_file, target_file)

        logger.info("Used time = [{}s].", round(time.time() - t_ckp, 2))
        logger.info(
            "Note that files in [{}] are soft links whose source files are in [{}]. If you want to use events, do not delete [{}].",
            raw_root,
            extract_root,
            extract_root,
        )
