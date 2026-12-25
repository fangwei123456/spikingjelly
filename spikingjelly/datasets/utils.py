import math
import os
import shutil
import struct
import warnings
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import torch
import torch.utils.data
import tqdm
from matplotlib import pyplot as plt
from torchvision import transforms

from .. import configure
from ..logger import logger


__all__ = [
    "np_savez",
    "save_as_pic",
    "play_frame",
    "load_aedat_v3",
    "load_ATIS_bin",
    "load_npz_frames",
    "integrate_events_segment_to_frame",
    "cal_fixed_frames_number_segment_index",
    "integrate_events_by_fixed_frames_number",
    "integrate_events_file_to_frames_file_by_fixed_frames_number",
    "integrate_events_by_fixed_duration",
    "integrate_events_file_to_frames_file_by_fixed_duration",
    "create_same_directory_structure",
    "split_to_train_test_set",
    "pad_sequence_collate",
    "padded_sequence_mask",
    "create_sub_dataset",
]


np_savez = np.savez_compressed if configure.save_datasets_compressed else np.savez


def _link_or_copy(source: Path, target: Path) -> bool:
    """Return ``True`` if ``target`` is a link, ``False`` if it is a copy."""
    try:
        target.symlink_to(source)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        shutil.copyfile(source, target)
        return False
    return True


def save_as_pic(
    x: Union[torch.Tensor, np.ndarray],
    save_pic_to: str = "./",
    pic_first_name: str = "pic",
) -> None:
    r"""
    **API Language** - :ref:`中文 <save_as_pic-cn>` | :ref:`English <save_as_pic-en>`

    ----

    .. _save_as_pic-cn:

    * **中文**

    将事件帧 ``x`` 保存为一组图片。函数会将 ``x[:, 0]`` 写入绿色通道、``x[:, 1]`` 写入蓝色通道，
    并按 ``{pic_first_name}_{t}.png`` 的格式逐帧保存。
    保存前像素值被裁剪到 ``[0, 1]``，因此大于 1 的事件计数按最大亮度显示。

    :param x: 形状为 ``[T, 2, H, W]`` 的帧序列
    :type x: Union[torch.Tensor, np.ndarray]

    :param save_pic_to: 图片保存目录
    :type save_pic_to: str

    :param pic_first_name: 图片文件名前缀，保存文件名形如 ``f"{pic_first_name}_{t}.png"``
    :type pic_first_name: str


    ----

    .. _save_as_pic-en:

    * **English**

    Save event frames in ``x`` as images. The function writes ``x[:, 0]`` to the
    green channel, ``x[:, 1]`` to the blue channel, and stores each frame as
    ``{pic_first_name}_{t}.png``. Pixel values are clipped to ``[0, 1]`` before
    saving, so event counts above 1 are shown at full intensity.

    :param x: frames with ``shape=[T, 2, H, W]``
    :type x: Union[torch.Tensor, np.ndarray]

    :param save_pic_to: where to store images
    :type save_pic_to: str

    :param pic_first_name: prefix for image names (stored image names are: ``f"{pic_first_name}_{t}.png"``)
    :type pic_first_name: str


    ----

    * **代码示例 | Example**

    .. code:: python

        save_as_pic(frame, './demo', 'first_pic')
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    save_pic_to = Path(save_pic_to)

    to_img = transforms.ToPILImage()
    img_tensor = torch.zeros([x.shape[0], 3, x.shape[2], x.shape[3]])
    img_tensor[:, 1] = x[:, 0]
    img_tensor[:, 2] = x[:, 1]
    img_tensor.clamp_(0, 1)

    for t in range(img_tensor.shape[0]):
        plt.imshow(to_img(img_tensor[t]))
        plt.axis("off")
        plt.savefig(
            save_pic_to / f"{pic_first_name}_{t}.png", bbox_inches="tight", pad_inches=0
        )


def play_frame(x: Union[torch.Tensor, np.ndarray], save_gif_to: str = None) -> None:
    r"""
    **API Language** - :ref:`中文 <play_frame-cn>` | :ref:`English <play_frame-en>`

    ----

    .. _play_frame-cn:

    * **中文**

    播放事件帧或将其保存为 gif。显示前像素值被裁剪到 ``[0, 1]``，
    因此大于 1 的事件计数按最大亮度显示。

    :param x: 形状为 ``shape=[T, 2, H, W]`` 的帧
    :type x: Union[torch.Tensor, np.ndarray]

    :param save_gif_to: 如果 ``None``，此函数将播放帧。
        如果不为 ``None``，此函数将不播放帧，而是将帧保存到路径 ``save_gif_to`` 中的 gif 文件
    :type save_gif_to: str

    ----

    .. _play_frame-en:

    * **English**

    Play event frames or save them as a gif. Pixel values are clipped to
    ``[0, 1]``, so event counts above 1 are shown at full intensity.

    :param x: frames with ``shape=[T, 2, H, W]``
    :type x: Union[torch.Tensor, np.ndarray]

    :param save_gif_to: If ``None``, this function will play the frames.
        If not ``None``, this function will not play the frames but save the
        frames to a gif file in the path ``save_gif_to``
    :type save_gif_to: str
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    to_img = transforms.ToPILImage()
    img_tensor = torch.zeros([x.shape[0], 3, x.shape[2], x.shape[3]])
    img_tensor[:, 1] = x[:, 0]
    img_tensor[:, 2] = x[:, 1]
    img_tensor.clamp_(0, 1)
    if save_gif_to is None:
        while True:
            for t in range(img_tensor.shape[0]):
                plt.imshow(to_img(img_tensor[t]))
                plt.pause(0.01)
    else:
        img_list = [to_img(frame) for frame in img_tensor]
        img_list[0].save(save_gif_to, save_all=True, append_images=img_list[1:], loop=0)
        logger.info("Save frames to [{}].", save_gif_to)


def load_aedat_v3(file_name: Union[str, Path]) -> dict:
    r"""
    **API Language** - :ref:`中文 <load_aedat_v3-cn>` | :ref:`English <load_aedat_v3-en>`

    ----

    .. _load_aedat_v3-cn:

    * **中文**

    此函数参考了 https://gitlab.com/inivation/dv/dv-python 编写。
    它可以用于 DVS128 Gesture。

    :param file_name: aedat v3 文件的路径
    :type file_name: Union[str, pathlib.Path]

    :return: 一个字典，其键为 ``['t', 'x', 'y', 'p']``，值为 ``numpy.ndarray``
    :rtype: dict

    ----

    .. _load_aedat_v3-en:

    * **English**

    This function is written by referring to https://gitlab.com/inivation/dv/dv-python .
    It can be used for DVS128 Gesture.

    :param file_name: path of the aedat v3 file
    :type file_name: Union[str, pathlib.Path]

    :return: a dict whose keys are ``['t', 'x', 'y', 'p']`` and values are ``numpy.ndarray``
    :rtype: dict
    """
    with open(file_name, "rb") as bin_f:
        # skip ascii header
        line = bin_f.readline()
        while line.startswith(b"#"):
            if line == b"#!END-HEADER\r\n":
                break
            line = bin_f.readline()

        txyp = {"t": [], "x": [], "y": [], "p": []}
        while True:
            header = bin_f.read(28)
            if not header:
                break

            # read header
            e_type = struct.unpack("H", header[0:2])[0]
            e_size = struct.unpack("I", header[4:8])[0]
            e_tsoverflow = struct.unpack("I", header[12:16])[0]
            e_capacity = struct.unpack("I", header[16:20])[0]

            data_length = e_capacity * e_size
            data = bin_f.read(data_length)

            if e_type == 1:
                for counter in range(0, len(data), e_size):
                    aer_data = struct.unpack("I", data[counter : counter + 4])[0]
                    timestamp = (
                        struct.unpack("I", data[counter + 4 : counter + 8])[0]
                        | e_tsoverflow << 31
                    )
                    x = (aer_data >> 17) & 0x00007FFF
                    y = (aer_data >> 2) & 0x00007FFF
                    pol = (aer_data >> 1) & 0x00000001
                    txyp["x"].append(x)
                    txyp["y"].append(y)
                    txyp["t"].append(timestamp)
                    txyp["p"].append(pol)
        return {key: np.asarray(value) for key, value in txyp.items()}


def load_ATIS_bin(file_name: Union[str, Path]) -> dict:
    r"""
    **API Language** - :ref:`中文 <load_ATIS_bin-cn>` | :ref:`English <load_ATIS_bin-en>`

    ----

    .. _load_ATIS_bin-cn:

    * **中文**

    此函数参考了 https://github.com/jackd/events-tfds 编写。
    每个 ATIS 二进制示例都是一个独立的二进制文件，包含一个事件列表。每个事件占用 40 位，如下所述：
    位 39 - 32: X地址（以像素为单位）
    位 31 - 24: Y地址（以像素为单位）
    位 23: 极性（0 表示 OFF，1 表示 ON）
    位 22 - 0: 时间戳（以微秒为单位）

    :param file_name: ATIS 二进制文件的路径
    :type file_name: Union[str, pathlib.Path]

    :return: 一个字典，其键为 ``['t', 'x', 'y', 'p']``，值为 ``numpy.ndarray``
    :rtype: dict

    ----

    .. _load_ATIS_bin-en:

    * **English**

    This function is written by referring to https://github.com/jackd/events-tfds .
    Each ATIS binary example is a separate binary file consisting of a list of events. Each event occupies 40 bits as described below:
    bit 39 - 32: Xaddress (in pixels)
    bit 31 - 24: Yaddress (in pixels)
    bit 23: Polarity (0 for OFF, 1 for ON)
    bit 22 - 0: Timestamp (in microseconds)

    :param file_name: path of the ATIS binary file
    :type file_name: Union[str, pathlib.Path]

    :return: a dict whose keys are ``['t', 'x', 'y', 'p']`` and values are ``numpy.ndarray``
    :rtype: dict
    """
    with open(file_name, "rb") as bin_f:
        # `& 128` 是取一个8位二进制数的最高位
        # `& 127` 是取其除了最高位，也就是剩下的7位
        raw_data = np.uint32(np.fromfile(bin_f, dtype=np.uint8))
        x = raw_data[0::5]
        y = raw_data[1::5]
        rd_2__5 = raw_data[2::5]
        p = (rd_2__5 & 128) >> 7
        t = ((rd_2__5 & 127) << 16) | (raw_data[3::5] << 8) | (raw_data[4::5])
    return {"t": t, "x": x, "y": y, "p": p}


def _save_atis_bin_as_npz(bin_file: Union[str, Path], np_file: Union[str, Path]):
    events = load_ATIS_bin(bin_file)
    np_savez(np_file, t=events["t"], x=events["x"], y=events["y"], p=events["p"])
    logger.debug("Save [{}] to [{}].", bin_file, np_file)


def load_npz_frames(file_name: Union[str, Path]) -> np.ndarray:
    r"""
    **API Language** - :ref:`中文 <load_npz_frames-cn>` | :ref:`English <load_npz_frames-en>`

    ----

    .. _load_npz_frames-cn:

    * **中文**

    :param file_name: 保存帧的 npz 文件的路径
    :type file_name: Union[str, pathlib.Path]

    :return: ``float32`` 帧数组
    :rtype: np.ndarray

    ----

    .. _load_npz_frames-en:

    * **English**

    :param file_name: path of the npz file that saves the frames
    :type file_name: Union[str, pathlib.Path]

    :return: frames with dtype ``float32``
    :rtype: np.ndarray
    """
    # Loading an .npz returns an NpzFile that keeps the ZIP archive open.
    with np.load(file_name) as frames_file:
        return frames_file["frames"].astype(np.float32)


def integrate_events_segment_to_frame(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    H: int,
    W: int,
    j_l: int = 0,
    j_r: Optional[int] = None,
) -> np.ndarray:
    r"""
    **API Language** - :ref:`中文 <integrate_events_segment_to_frame-cn>` | :ref:`English <integrate_events_segment_to_frame-en>`

    ----

    .. _integrate_events_segment_to_frame-cn:

    * **中文**

    将双通道帧记为 :math:`F`，像素 :math:`(p, x, y)` 的像素值是从索引在 :math:`[j_{l}, j_{r})` 内的事件数据积分得到的：

    .. math::

        F(p, x, y) = \sum_{i = j_{l}}^{j_{r} - 1} \mathcal{I}_{p, x, y}(p_{i}, x_{i}, y_{i})

    其中 :math:`\lfloor \cdot \rfloor` 是取整运算，:math:`\mathcal{I}_{p, x, y}(p_{i}, x_{i}, y_{i})` 是指示函数，仅在 :math:`(p, x, y) = (p_{i}, x_{i}, y_{i})` 时等于 1。

    :param x: 事件的 x 坐标
    :type x: numpy.ndarray

    :param y: 事件的 y 坐标
    :type y: numpy.ndarray

    :param p: 事件的极性
    :type p: numpy.ndarray

    :param H: 帧的高度
    :type H: int

    :param W: 帧的宽度
    :type W: int

    :param j_l: 积分区间的起始索引（包含）
    :type j_l: int

    :param j_r: 积分区间的右端索引（不包含）。默认为 ``None``，表示包含所有事件
    :type j_r: Optional[int]

    :return: 单个双通道帧
    :rtype: np.ndarray

    ----

    .. _integrate_events_segment_to_frame-en:

    * **English**

    Denote a two channels frame as :math:`F` and a pixel at :math:`(p, x, y)` as :math:`F(p, x, y)`, the pixel value is integrated from the events data whose indices are in :math:`[j_{l}, j_{r})`:

    .. math::

        F(p, x, y) = \sum_{i = j_{l}}^{j_{r} - 1} \mathcal{I}_{p, x, y}(p_{i}, x_{i}, y_{i})

    where :math:`\lfloor \cdot \rfloor` is the floor operation, :math:`\mathcal{I}_{p, x, y}(p_{i}, x_{i}, y_{i})` is an indicator function and it equals 1 only when :math:`(p, x, y) = (p_{i}, x_{i}, y_{i})`.

    :param x: x-coordinate of events
    :type x: numpy.ndarray

    :param y: y-coordinate of events
    :type y: numpy.ndarray

    :param p: polarity of events
    :type p: numpy.ndarray

    :param H: height of the frame
    :type H: int

    :param W: width of the frame
    :type W: int

    :param j_l: the start index of the integral interval, which is included
    :type j_l: int

    :param j_r: the right index of the integral interval, which is not included. Defaults to ``None``, meaning all events are included
    :type j_r: Optional[int]

    :return: a single two-channel frame
    :rtype: np.ndarray
    """
    # Indexed ``+=`` can lose repeated positions; bincount accumulates every event.
    x = x[j_l:j_r].astype(int)  # avoid overflow
    y = y[j_l:j_r].astype(int)
    p = p[j_l:j_r] != 0
    position = p.astype(int) * H * W + y * W + x
    return np.bincount(position, minlength=2 * H * W).reshape(2, H, W).astype(float)


def cal_fixed_frames_number_segment_index(
    events_t: np.ndarray, split_by: str, frames_num: int
) -> tuple:
    r"""
    **API Language** - :ref:`中文 <cal_fixed_frames_number_segment_index-cn>` | :ref:`English <cal_fixed_frames_number_segment_index-en>`

    ----

    .. _cal_fixed_frames_number_segment_index-cn:

    * **中文**

    将 ``frames_num`` 记为 :math:`M`，如果 ``split_by`` 为 ``'time'``，则

    .. math::
        :nowrap:

        \begin{align*}
        \Delta T & = [\frac{t_{N-1} - t_{0}}{M}] \\
        j_{l} & = \mathop{\arg\min}\limits_{k} \{t_{k} | t_{k} \geq t_{0} + \Delta T \cdot j\} \\
        j_{r} & = \begin{cases} \mathop{\arg\max}\limits_{k} \{t_{k} | t_{k} < t_{0} + \Delta T \cdot (j + 1)\} + 1, & j < M - 1 \\ N, & j = M - 1 \end{cases}
        \end{align*}

    帧宽 :math:`\Delta T` 按输入时间戳的单位向下取整，余下的事件归入最后一帧。
    若请求多帧且帧宽为零（包括时间戳全部相同的情况），则发出
    :class:`RuntimeWarning`，所有事件仍归入最后一帧。请检查时间单位或减少帧数。
    只有允许将同时发生的事件分到不同帧时，才考虑按事件数分帧。

    如果 ``split_by`` 为 ``'number'``，则

    .. math::
        :nowrap:

        \begin{align*}
        j_{l} & = [\frac{N}{M}] \cdot j \\
        j_{r} & = \begin{cases} [\frac{N}{M}] \cdot (j + 1), & j < M - 1 \\ N, & j = M - 1 \end{cases}
        \end{align*}

    :param events_t: 一维事件时间戳。``split_by='time'`` 时须非空且非降序，允许重复。
    :type events_t: numpy.ndarray

    :param split_by: 'time' 或 'number'
    :type split_by: str

    :param frames_num: 帧的数量，须为正整数。
    :type frames_num: int

    :return: 一个元组 ``(j_l, j_r)``
    :rtype: tuple
    :raises IndexError: ``split_by='time'`` 且 ``events_t`` 为空。

    ----

    .. _cal_fixed_frames_number_segment_index-en:

    * **English**

    Denote ``frames_num`` as :math:`M`, if ``split_by`` is ``'time'``, then

    .. math::
        :nowrap:

        \begin{align*}
        \Delta T & = [\frac{t_{N-1} - t_{0}}{M}] \\
        j_{l} & = \mathop{\arg\min}\limits_{k} \{t_{k} | t_{k} \geq t_{0} + \Delta T \cdot j\} \\
        j_{r} & = \begin{cases} \mathop{\arg\max}\limits_{k} \{t_{k} | t_{k} < t_{0} + \Delta T \cdot (j + 1)\} + 1, & j < M - 1 \\ N, & j = M - 1 \end{cases}
        \end{align*}

    The frame width :math:`\Delta T` is rounded down in the input timestamp units.
    The last frame receives the remaining events. If multiple frames are requested
    and the width is zero, including when all timestamps are equal, a
    :class:`RuntimeWarning` is issued and all events still go to the last frame.
    Check the timestamp units or use fewer frames. Split by event count only if
    simultaneous events may be assigned to different frames.

    If ``split_by`` is ``'number'``, then

    .. math::
        :nowrap:

        \begin{align*}
        j_{l} & = [\frac{N}{M}] \cdot j \\
        j_{r} & = \begin{cases} [\frac{N}{M}] \cdot (j + 1), & j < M - 1 \\ N, & j = M - 1 \end{cases}
        \end{align*}

    :param events_t: One-dimensional event timestamps. For ``split_by='time'``,
        the array must be nonempty and nondecreasing. Duplicates are allowed.
    :type events_t: numpy.ndarray

    :param split_by: 'time' or 'number'
    :type split_by: str

    :param frames_num: Number of frames, a positive integer.
    :type frames_num: int

    :return: a tuple ``(j_l, j_r)``
    :rtype: tuple
    :raises IndexError: If ``split_by='time'`` and ``events_t`` is empty.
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
        dt = (events_t[-1] - events_t[0]) // frames_num
        if frames_num > 1 and dt == 0:
            warnings.warn(
                'With split_by="time", a zero frame width (dt=0) puts all events '
                "in the last frame. Check timestamp units or use fewer frames. "
                'Use split_by="number" only if simultaneous events may be split.',
                RuntimeWarning,
                stacklevel=2,
            )
        for i in range(frames_num):
            t_l = dt * i + events_t[0]
            j_l[i] = np.searchsorted(events_t, t_l, side="left")

        # As documented, frame j ends at t_0 + dt * (j + 1), the start of frame
        # j + 1. Computing it as ``t_l + dt`` instead can round differently for
        # float timestamps and drop or double-count an event on the boundary.
        j_r[:-1] = j_l[1:]
        j_r[-1] = N
    else:
        raise NotImplementedError

    return j_l, j_r


def integrate_events_by_fixed_frames_number(
    events: dict, split_by: str, frames_num: int, H: int, W: int
) -> np.ndarray:
    r"""
    **API Language** - :ref:`中文 <integrate_events_by_fixed_frames_number-cn>` | :ref:`English <integrate_events_by_fixed_frames_number-en>`

    ----

    .. _integrate_events_by_fixed_frames_number-cn:

    * **中文**

    按固定帧数将事件积分到帧中。
    详见 :func:`cal_fixed_frames_number_segment_index` 和 :func:`integrate_events_segment_to_frame`。

    :param events: 一个字典，其键为 ``['t', 'x', 'y', 'p']``，值为 ``numpy.ndarray``
    :type events: dict

    :param split_by: 'time' 或 'number'
    :type split_by: str

    :param frames_num: 帧的数量
    :type frames_num: int

    :param H: 帧的高度
    :type H: int

    :param W: 帧的宽度
    :type W: int

    :return: 帧
    :rtype: np.ndarray

    ----

    .. _integrate_events_by_fixed_frames_number-en:

    * **English**

    Integrate events to frames by fixed frames number.
    See :func:`cal_fixed_frames_number_segment_index` and
    :func:`integrate_events_segment_to_frame` for more details.

    :param events: a dict whose keys are ``['t', 'x', 'y', 'p']`` and values are ``numpy.ndarray``
    :type events: dict

    :param split_by: 'time' or 'number'
    :type split_by: str

    :param frames_num: the number of frames
    :type frames_num: int

    :param H: the height of frame
    :type H: int

    :param W: the width of frame
    :type W: int

    :return: frames
    :rtype: np.ndarray
    """
    t, x, y, p = (events[key] for key in ("t", "x", "y", "p"))
    j_l, j_r = cal_fixed_frames_number_segment_index(t, split_by, frames_num)
    frames = np.zeros([frames_num, 2, H, W])
    for i in range(frames_num):
        frames[i] = integrate_events_segment_to_frame(x, y, p, H, W, j_l[i], j_r[i])
    return frames


def integrate_events_file_to_frames_file_by_fixed_frames_number(
    loader: Callable,
    events_np_file: str,
    output_dir: str,
    split_by: str,
    frames_num: int,
    H: int,
    W: int,
    print_save: bool = False,
) -> None:
    """
    **API Language** - :ref:`中文 <integrate_events_file_to_frames_file_by_fixed_frames_number-cn>` | :ref:`English <integrate_events_file_to_frames_file_by_fixed_frames_number-en>`

    ----

    .. _integrate_events_file_to_frames_file_by_fixed_frames_number-cn:

    * **中文**

    将单个事件文件按固定帧数积分成帧，并将结果保存到 ``output_dir`` 下与 ``events_np_file`` 同名的
    ``.npz`` 文件中。保存文件包含键 ``frames``。

    :param loader: 从 ``events_np_file`` 加载事件字典的函数
    :type loader: Callable

    :param events_np_file: 事件文件路径
    :type events_np_file: str

    :param output_dir: 帧文件输出目录
    :type output_dir: str

    :param split_by: ``'time'`` 或 ``'number'``
    :type split_by: str

    :param frames_num: 帧数量
    :type frames_num: int

    :param H: 帧高度
    :type H: int

    :param W: 帧宽度
    :type W: int

    :param print_save: 若为 ``True``, 则通过 SpikingJelly logger 以 DEBUG 级别记录
        保存路径; 应用程序需配置包级 logger 才能看到该记录
    :type print_save: bool


    ----

    .. _integrate_events_file_to_frames_file_by_fixed_frames_number-en:

    * **English**

    Integrate an event file to frames by a fixed frame count and save it. The
    saved archive contains the ``frames`` key.
    See :func:`cal_fixed_frames_number_segment_index` and
    :func:`integrate_events_segment_to_frame` for more details.

    :param loader: a function that can load events from `events_np_file`
    :type loader: Callable

    :param events_np_file: path of the events np file
    :type events_np_file: str

    :param output_dir: output directory for saving the frames
    :type output_dir: str

    :param split_by: 'time' or 'number'
    :type split_by: str

    :param frames_num: the number of frames
    :type frames_num: int

    :param H: the height of frame
    :type H: int

    :param W: the width of frame
    :type W: int

    :param print_save: If ``True``, log saved file paths at DEBUG level through the
        SpikingJelly logger; applications must configure the package logger to see it.
    :type print_save: bool
    """
    fname = os.path.join(output_dir, os.path.basename(events_np_file))
    np_savez(
        fname,
        frames=integrate_events_by_fixed_frames_number(
            loader(events_np_file), split_by, frames_num, H, W
        ),
    )
    if print_save:
        logger.debug("Frames [{}] saved.", fname)


def integrate_events_by_fixed_duration(
    events: dict, duration: int, H: int, W: int
) -> np.ndarray:
    r"""
    **API Language** - :ref:`中文 <integrate_events_by_fixed_duration-cn>` | :ref:`English <integrate_events_by_fixed_duration-en>`

    ----

    .. _integrate_events_by_fixed_duration-cn:

    * **中文**

    按每帧固定时间时长将事件积分到帧中。

    :param events: 一个字典，其键为 ``['t', 'x', 'y', 'p']``，值为 ``numpy.ndarray``
    :type events: dict

    :param duration: 每帧的时长，必须为正，单位与事件时间戳相同
    :type duration: int

    :param H: 帧的高度
    :type H: int

    :param W: 帧的宽度
    :type W: int

    :return: 帧，形状为 ``[T, 2, H, W]``。``T`` 至少为 1：若所有事件的时间戳相同，
        则全部事件积分到同一帧中。
    :rtype: np.ndarray
    :raises ValueError: 若 ``duration <= 0``。

    ----

    .. _integrate_events_by_fixed_duration-en:

    * **English**

    Integrate events to frames by fixed time duration of each frame.

    :param events: a dict whose keys are ``['t', 'x', 'y', 'p']`` and values are ``numpy.ndarray``
    :type events: dict

    :param duration: Positive frame duration in the same units as event timestamps.
    :type duration: int

    :param H: the height of frame
    :type H: int

    :param W: the width of frame
    :type W: int

    :return: frames with shape ``[T, 2, H, W]``. ``T`` is at least 1: if all
        events share one timestamp, they are integrated into a single frame.
    :rtype: np.ndarray
    :raises ValueError: If ``duration <= 0``.
    """
    if duration <= 0:
        raise ValueError("duration must be positive")

    x = events["x"]
    y = events["y"]
    t = events["t"]
    p = events["p"]
    N = t.size

    t = t - t.min()

    # equal timestamps span no time, but the events still need one frame
    frames_num = max(1, math.ceil(t[-1] / duration))
    frames = np.zeros([frames_num, 2, H, W])
    frame_index = t // duration
    left = 0

    for i in range(frames_num - 1):
        right = np.searchsorted(frame_index, i + 1, side="left")
        frames[i] = integrate_events_segment_to_frame(x, y, p, H, W, left, right)
        left = right

    frames[-1] = integrate_events_segment_to_frame(x, y, p, H, W, left, N)
    return frames


def integrate_events_file_to_frames_file_by_fixed_duration(
    loader: Callable,
    events_np_file: str,
    output_dir: str,
    duration: int,
    H: int,
    W: int,
    print_save: bool = False,
) -> int:
    r"""
    **API Language** - :ref:`中文 <integrate_events_file_to_frames_file_by_fixed_duration-cn>` | :ref:`English <integrate_events_file_to_frames_file_by_fixed_duration-en>`

    ----

    .. _integrate_events_file_to_frames_file_by_fixed_duration-cn:

    * **中文**

    按每帧固定时间时长将事件积分到帧中并保存。

    :param loader: 一个可以从 `events_np_file` 加载事件的函数
    :type loader: Callable

    :param events_np_file: 事件的 np 文件的路径
    :type events_np_file: str

    :param output_dir: 保存帧的输出目录
    :type output_dir: str

    :param duration: 每帧的时长，必须为正，单位与事件时间戳相同
    :type duration: int

    :param H: 帧的高度
    :type H: int

    :param W: 帧的宽度
    :type W: int

    :param print_save: 如果 ``True``, 则通过 SpikingJelly logger 以 DEBUG 级别记录
        保存路径; 应用程序需配置包级 logger 才能看到该记录。
    :type print_save: bool

    :return: 帧的数量
    :rtype: int
    :raises ValueError: 若 ``duration <= 0``。

    ----

    .. _integrate_events_file_to_frames_file_by_fixed_duration-en:

    * **English**

    Integrate events to frames by fixed time duration of each frame.

    :param loader: a function that can load events from `events_np_file`
    :type loader: Callable

    :param events_np_file: path of the events np file
    :type events_np_file: str

    :param output_dir: output directory for saving the frames
    :type output_dir: str

    :param duration: Positive frame duration in the same units as event timestamps.
    :type duration: int

    :param H: the height of frame
    :type H: int

    :param W: the weight of frame
    :type W: int

    :param print_save: If ``True``, log saved file paths at DEBUG level through the
        SpikingJelly logger; applications must configure the package logger to see it.
    :type print_save: bool

    :return: number of frames saved
    :rtype: int
    :raises ValueError: If ``duration <= 0``.
    """
    frames = integrate_events_by_fixed_duration(loader(events_np_file), duration, H, W)
    fname, _ = os.path.splitext(os.path.basename(events_np_file))
    fname = os.path.join(output_dir, f"{fname}_{frames.shape[0]}.npz")
    np_savez(fname, frames=frames)
    if print_save:
        logger.debug("Frames [{}] saved.", fname)
    return frames.shape[0]


def create_same_directory_structure(
    source_dir: Union[str, Path], target_dir: Union[str, Path]
) -> None:
    r"""
    **API Language** - :ref:`中文 <create_same_directory_structure-cn>` | :ref:`English <create_same_directory_structure-en>`

    ----

    .. _create_same_directory_structure-cn:

    * **中文**

    在 ``target_dir`` 中创建与 ``source_dir`` 相同的目录结构。

    :param source_dir: 要复制的目录的路径
    :type source_dir: Union[str, pathlib.Path]

    :param target_dir: 要复制到的目录的路径
    :type target_dir: Union[str, pathlib.Path]


    ----

    .. _create_same_directory_structure-en:

    * **English**

    Create the same directory structure in ``target_dir`` with that of ``source_dir``.

    :param source_dir: Path of the directory that be copied from
    :type source_dir: Union[str, pathlib.Path]

    :param target_dir: Path of the directory that be copied to
    :type target_dir: Union[str, pathlib.Path]
    """
    for sub_dir_name in os.listdir(source_dir):
        source_sub_dir = os.path.join(source_dir, sub_dir_name)
        if os.path.isdir(source_sub_dir):
            target_sub_dir = os.path.join(target_dir, sub_dir_name)
            os.mkdir(target_sub_dir)
            logger.debug("Mkdir [{}].", target_sub_dir)
            create_same_directory_structure(source_sub_dir, target_sub_dir)


def split_to_train_test_set(
    train_ratio: float,
    origin_dataset: torch.utils.data.Dataset,
    num_classes: int,
    random_split: bool = False,
):
    r"""
    **API Language** - :ref:`中文 <split_to_train_test_set-cn>` | :ref:`English <split_to_train_test_set-en>`

    ----

    .. _split_to_train_test_set-cn:

    * **中文**

    :param train_ratio: 将原始数据集按此比例划分为训练集
    :type train_ratio: float

    :param origin_dataset: 原始数据集
    :type origin_dataset: torch.utils.data.Dataset

    :param num_classes: 总类别数，例如 MNIST 数据集为 ``10``
    :type num_classes: int

    :param random_split: 如果 ``False``，每个类的前半部分样本将包含在训练集中，其余部分包含在测试集中。
        如果 ``True``，此函数将随机划分每个类别的样本。
        随机性由 ``numpy.random.seed`` 控制
    :type random_split: bool

    :return: 一个元组 ``(train_set, test_set)``, 二者均为基于 ``origin_dataset`` 构造的
        :class:`torch.utils.data.Subset`
    :rtype: tuple[torch.utils.data.Subset, torch.utils.data.Subset]

    ----

    .. _split_to_train_test_set-en:

    * **English**

    :param train_ratio: split the ratio of the origin dataset as the train set
    :type train_ratio: float

    :param origin_dataset: the origin dataset
    :type origin_dataset: torch.utils.data.Dataset

    :param num_classes: total classes number, e.g., ``10`` for the MNIST dataset
    :type num_classes: int

    :param random_split: If ``False``, the front ratio of samples in each classes will
        be included in train set, while the reset will be included in test set.
        If ``True``, this function will split samples in each classes randomly.
        The randomness is controlled by ``numpy.random.seed``
    :type random_split: bool

    :return: a tuple ``(train_set, test_set)``, where both elements are
        :class:`torch.utils.data.Subset` instances built from ``origin_dataset``
    :rtype: tuple[torch.utils.data.Subset, torch.utils.data.Subset]
    """
    label_idx = [[] for _ in range(num_classes)]

    for i, item in enumerate(tqdm.tqdm(origin_dataset)):
        label_idx[_class_index(item)].append(i)
    train_idx, test_idx = _split_class_indices(label_idx, train_ratio, random_split)
    return torch.utils.data.Subset(origin_dataset, train_idx), torch.utils.data.Subset(
        origin_dataset, test_idx
    )


def _class_index(item):
    label = item[1]
    return label.item() if isinstance(label, (np.ndarray, torch.Tensor)) else label


def _split_class_indices(label_idx, train_ratio, random_split):
    train_idx = []
    test_idx = []
    if random_split:
        for indices in label_idx:
            np.random.shuffle(indices)
    for indices in label_idx:
        pos = math.ceil(len(indices) * train_ratio)
        train_idx.extend(indices[:pos])
        test_idx.extend(indices[pos:])
    return train_idx, test_idx


def pad_sequence_collate(batch: list):
    """
    **API Language** - :ref:`中文 <pad_sequence_collate-cn>` | :ref:`English <pad_sequence_collate-en>`

    ----

    .. _pad_sequence_collate-cn:

    * **中文**

    可作为 ``DataLoader`` 的 ``collate_fn`` 处理变长序列样本，例如按固定时长积分为帧的
    ``NeuromorphicDatasetFolder``。函数会将每个 ``x`` 转成 ``torch.Tensor``，再用
    ``torch.nn.utils.rnn.pad_sequence(..., batch_first=True)`` 补齐。

    :param batch: 样本列表，每个样本形如 ``(x, y)``，其中 ``x`` 是长度可变的序列，``y`` 是标签
    :type batch: list

    :return: ``(x_p, y, x_len)``, 其中 ``x_p`` 是按相同长度补齐后的批数据,
        ``y`` 是标签张量, ``x_len`` 是各样本原始长度张量
    :rtype: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    ----

    .. _pad_sequence_collate-en:

    * **English**

    This function can be used as the ``collate_fn`` for ``DataLoader`` to process
    the dataset with variable length, e.g., a ``NeuromorphicDatasetFolder`` with
    fixed duration to integrate events to frames.

    :param batch: a list of samples ``(x, y)``, where ``x`` is a variable-length
        sequence and ``y`` is the label
    :type batch: list

    :return: batched samples ``(x_p, y, x_len)``, where ``x_p`` is padded ``x``
        to the same length, ``y`` is the label, and ``x_len`` is the length of
        ``x``
    :rtype: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    ----

    * **代码示例 | Example**

    .. code-block:: python

        class VariableLengthDataset(torch.utils.data.Dataset):
            def __init__(self, n=1000):
                super().__init__()
                self.n = n

            def __getitem__(self, i):
                return torch.rand([i + 1, 2]), self.n - i - 1

            def __len__(self):
                return self.n


        loader = torch.utils.data.DataLoader(
            VariableLengthDataset(n=32),
            batch_size=2,
            collate_fn=pad_sequence_collate,
            shuffle=True,
        )

        for i, (x_p, label, x_len) in enumerate(loader):
            print(f"x_p.shape={x_p.shape}, label={label}, x_len={x_len}")
            if i == 2:
                break

    Outputs:

    .. code-block:: bash

        x_p.shape=torch.Size([2, 18, 2]), label=tensor([14, 30]), x_len=tensor([18,  2])
        x_p.shape=torch.Size([2, 29, 2]), label=tensor([3, 6]), x_len=tensor([29, 26])
        x_p.shape=torch.Size([2, 23, 2]), label=tensor([ 9, 23]), x_len=tensor([23,  9])
    """
    x_list, y_list = zip(*batch, strict=True)
    x_list = [torch.as_tensor(x) for x in x_list]

    return (
        torch.nn.utils.rnn.pad_sequence(x_list, batch_first=True),
        torch.as_tensor(y_list),
        torch.as_tensor([x.shape[0] for x in x_list]),
    )


def padded_sequence_mask(sequence_len: torch.Tensor, T: Optional[int] = None):
    r"""
    **API Language** - :ref:`中文 <padded_sequence_mask-cn>` | :ref:`English <padded_sequence_mask-en>`

    ----

    .. _padded_sequence_mask-cn:

    * **中文**

    根据每个样本的有效序列长度生成形状为 ``[T, N]`` 的布尔掩码。若 ``T`` 为 ``None``，
    则使用 ``sequence_len`` 中的最大值。掩码通过 PyTorch 广播生成。

    :param sequence_len: 形状为 ``[N]`` 的张量，包含每个 batch 元素的序列长度
    :type sequence_len: torch.Tensor

    :param T: 序列最大长度。若为 ``None``，则取 ``sequence_len`` 中的最大值
    :type T: Optional[int]

    :return: 形状为 ``[T, N]`` 的布尔掩码，填充位置为 ``False``
    :rtype: torch.Tensor

    ----

    .. _padded_sequence_mask-en:

    * **English**

    Generate a bool mask with shape ``[T, N]`` from the valid sequence length of
    each sample. If ``T`` is ``None``, the maximum element in ``sequence_len``
    will be used. The mask is generated with PyTorch broadcasting.

    :param sequence_len: a tensor ``shape = [N]`` that contains sequence lengths
        of each batch element
    :type sequence_len: torch.Tensor

    :param T: the maximum length of sequences. If ``None``, the maximum element
        in ``sequence_len`` will be used as ``T``
    :type T: Optional[int]

    :return: a bool mask with shape = [T, N], where the padded position is ``False``
    :rtype: torch.Tensor

    ----

    * **代码示例 | Example**

    .. code-block:: python

        x1 = torch.rand([2, 6])
        x2 = torch.rand([3, 6])
        x3 = torch.rand([4, 6])
        x = torch.nn.utils.rnn.pad_sequence([x1, x2, x3])  # [T, N, *]
        print(f"x.shape={x.shape}")
        x_len = torch.as_tensor([x1.shape[0], x2.shape[0], x3.shape[0]])
        mask = padded_sequence_mask(x_len)
        print(f"mask.shape={mask.shape}")
        print(f"mask=\n{mask}")

    Outputs:

    .. code-block:: bash

        x.shape= torch.Size([4, 3, 6])
        mask.shape= torch.Size([4, 3])
        mask=
         tensor([[ True,  True,  True],
                [ True,  True,  True],
                [False,  True,  True],
                [False, False,  True]])
    """
    if T is None:
        T = sequence_len.max().item()
    return torch.arange(T, device=sequence_len.device)[:, None] < sequence_len[None, :]


def create_sub_dataset(
    source_dir: str, target_dir: str, ratio: float, use_soft_link=True, randomly=False
):
    """
    **API Language** - :ref:`中文 <create_sub_dataset-cn>` | :ref:`English <create_sub_dataset-en>`

    ----

    .. _create_sub_dataset-cn:

    * **中文**

    从原始数据集中按类别子目录结构复制一个子数据集。每个叶子目录会按 ``ratio`` 选择样本；
    若 ``use_soft_link`` 为 ``True`` 则创建软链接，否则复制文件。若 ``randomly`` 为 ``True``，
    则使用 ``numpy.random.shuffle`` 随机打乱待选文件顺序。

    :param source_dir: 原始数据集目录
    :type source_dir: str

    :param target_dir: 子数据集目录
    :type target_dir: str

    :param ratio: 子数据集从原始数据集中复制的样本比例
    :type ratio: float

    :param use_soft_link: 若为 ``True``，则使用软链接；否则直接复制文件。在没有符号链接权限的
        Windows 上，``True`` 会退化为复制文件：副本占用额外磁盘空间，且不会随源文件更新
    :type use_soft_link: bool

    :param randomly: 若为 ``True``，则随机选择复制的文件。随机性由 ``numpy.random.seed`` 控制
    :type randomly: bool


    ----

    .. _create_sub_dataset-en:

    * **English**

    Create a sub dataset with copy ``ratio`` of samples from the origin dataset.

    :param source_dir: the directory path of the origin dataset
    :type source_dir: str

    :param target_dir: the directory path of the sub dataset
    :type target_dir: str

    :param ratio: the ratio of samples the sub dataset will copy from the
        origin dataset
    :type ratio: float

    :param use_soft_link: if ``True``, the sub dataset will use soft links;
        otherwise, it will copy files. On Windows without the symlink privilege,
        ``True`` falls back to copies, which use extra disk space and do not
        follow later changes to the source files
    :type use_soft_link: bool

    :param randomly: if ``True``, the files copied from the origin dataset will
        be picked up randomly.
        The randomness is controlled by ``numpy.random.seed``
    :type randomly: bool
    """
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        logger.debug("Mkdir [{}].", target_dir)
    create_same_directory_structure(source_dir, target_dir)

    for e_root, _, e_files in os.walk(source_dir, followlinks=True):
        if e_files:
            output_dir = os.path.join(target_dir, os.path.relpath(e_root, source_dir))
            samples_number = len(e_files) if ratio >= 1.0 else int(ratio * len(e_files))
            if samples_number == 0:
                logger.warning(
                    "No samples selected from [{}] for output [{}].",
                    e_root,
                    output_dir,
                )
            if randomly:
                np.random.shuffle(e_files)
            linked = 0
            for i, e_file in enumerate(e_files):
                if i >= samples_number:
                    break
                source_file = os.path.join(e_root, e_file)
                target_file = os.path.join(output_dir, os.path.basename(source_file))
                if use_soft_link:
                    linked += _link_or_copy(Path(source_file), Path(target_file))
                else:
                    shutil.copyfile(source_file, target_file)
            logger.debug(
                "[{}] files in [{}] were linked and [{}] copied to [{}].",
                linked,
                e_root,
                samples_number - linked,
                output_dir,
            )
