import io
import logging
from os import PathLike
from typing import Callable, Mapping, Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from datasets import load_dataset
except ImportError as exc:
    logging.info("Hugging Face datasets is unavailable: %s", exc)
    load_dataset = None

__all__ = ["I2EDataset", "list_datasets"]


def list_datasets() -> None:
    r"""
    **API Language** - :ref:`中文 <i2e-list-datasets-cn>` | :ref:`English <i2e-list-datasets-en>`

    ----

    .. _i2e-list-datasets-cn:

    * **中文**

    从 Hugging Face 查询 I2E 数据集的配置及其可用分片，并逐行打印结果。
    查询需要安装 ``datasets``，可能访问网络。

    :raises ImportError: 无法导入 Hugging Face ``datasets`` 的查询函数时。

    ----

    .. _i2e-list-datasets-en:

    * **English**

    Queries the I2E dataset configurations and their available splits from
    Hugging Face and prints each result on a separate line. The query requires
    ``datasets`` and may access the network.

    :raises ImportError: If the Hugging Face ``datasets`` query functions cannot
        be imported.
    """
    try:
        from datasets import get_dataset_config_names, get_dataset_split_names
    except ImportError as exc:
        raise ImportError(
            "Listing I2E datasets requires Hugging Face datasets; "
            "install it with `pip install datasets`."
        ) from exc

    repo_id = "UESTC-BICS/I2E"
    for name in get_dataset_config_names(repo_id):
        splits = get_dataset_split_names(repo_id, config_name=name)
        print(f"{name}: {splits}")


def _unpack_event_data(
    item: Union[Mapping[str, bytes], str, PathLike], use_io: bool = True
) -> torch.Tensor:
    r"""
    **API Language** - :ref:`中文 <i2e-unpack-cn>` | :ref:`English <i2e-unpack-en>`

    ----

    .. _i2e-unpack-cn:

    * **中文**

    解码 I2E 的 NumPy 二进制数据，读取四个原生字节序的 uint16 形状值，
    并展开后续按位打包的事件数据。

    :param item: ``use_io=True`` 时为包含 ``data`` 字节的样本；否则为 NumPy 文件路径。
    :type item: Union[Mapping[str, bytes], str, PathLike]
    :param use_io: 是否从样本的 ``data`` 字段读取，默认为 ``True``。
    :type use_io: bool
    :return: CPU 上的 float32 张量，形状为 ``[T, C, H, W]``，值为 0 或 1。
    :rtype: torch.Tensor

    ----

    .. _i2e-unpack-en:

    * **English**

    Decodes I2E NumPy binary data: four native-endian uint16 shape values followed
    by bit-packed events.

    :param item: A sample containing ``data`` bytes when ``use_io=True``; otherwise
        a path to a NumPy file.
    :type item: Union[Mapping[str, bytes], str, PathLike]
    :param use_io: Whether to read the sample's ``data`` field; defaults to ``True``.
    :type use_io: bool
    :return: A CPU float32 tensor of shape ``[T, C, H, W]`` containing 0 or 1.
    :rtype: torch.Tensor
    """
    if use_io:
        with io.BytesIO(item["data"]) as f:
            raw_data = np.load(f, allow_pickle=False)
    else:
        raw_data = np.load(item, allow_pickle=False)

    header_size = 4 * 2
    shape_header = raw_data[:header_size].view(np.uint16)
    original_shape = tuple(shape_header)

    packed_body = raw_data[header_size:]
    unpacked = np.unpackbits(packed_body)

    num_elements = np.prod(original_shape)
    event_flat = unpacked[:num_elements]
    event_data = event_flat.reshape(original_shape).astype(np.float32, copy=True)

    return torch.from_numpy(event_data)


class I2EDataset(Dataset):
    def __init__(
        self,
        cache_dir: Optional[Union[str, PathLike]],
        dataset_name: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        **kwargs: object,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <i2e-dataset-init-cn>` | :ref:`English <i2e-dataset-init-en>`

        ----

        .. _i2e-dataset-init-cn:

        * **中文**

        从 Hugging Face 加载 I2E 数据集并按需解码事件帧。需要安装可选依赖
        ``datasets``；首次加载可能下载数据并写入缓存。

        :param cache_dir: Hugging Face 缓存目录；``None`` 使用其默认目录。
        :type cache_dir: Optional[Union[str, PathLike]]
        :param dataset_name: 数据集配置名，例如 ``"I2E-CIFAR10"``。
        :type dataset_name: str
        :param split: Hugging Face 数据集分片，如 ``"train"`` 和
            ``"validation"``；默认为 ``"train"``，可用分片取决于数据集配置。
        :type split: str
        :param transform: 应用于解码事件张量的可选变换，默认 ``None``。
        :type transform: Optional[Callable]
        :param target_transform: 应用于标签的可选变换，默认 ``None``。
        :type target_transform: Optional[Callable]
        :param kwargs: 传递给 Hugging Face ``load_dataset`` 的其他关键字参数，不支持 ``streaming=True``。
        :type kwargs: object
        :raises ValueError: 当 ``streaming=True`` 时。
        :raises ImportError: 未安装 Hugging Face ``datasets`` 时。

        ----

        .. _i2e-dataset-init-en:

        * **English**

        Loads an I2E dataset from Hugging Face and decodes event frames on access.
        The optional ``datasets`` package is required; initial loading may download
        data and write it to the cache.

        :param cache_dir: Hugging Face cache directory, or ``None`` for its default.
        :type cache_dir: Optional[Union[str, PathLike]]
        :param dataset_name: Dataset configuration, such as ``"I2E-CIFAR10"``.
        :type dataset_name: str
        :param split: Hugging Face dataset split, such as ``"train"`` or
            ``"validation"``; defaults to ``"train"``. Availability depends on
            the dataset configuration.
        :type split: str
        :param transform: Optional transform applied to the decoded tensor; default ``None``.
        :type transform: Optional[Callable]
        :param target_transform: Optional label transform; default ``None``.
        :type target_transform: Optional[Callable]
        :param kwargs: Additional keyword arguments passed to Hugging Face
            ``load_dataset``. ``streaming=True`` is unsupported.
        :type kwargs: object
        :raises ValueError: If ``streaming=True``.
        :raises ImportError: If Hugging Face ``datasets`` is not installed.

        .. code-block:: python

            from spikingjelly.datasets.i2e import I2EDataset
            from torch.utils.data import DataLoader

            dataset = I2EDataset("./hf_cache", "I2E-CIFAR10", split="train")
            events, labels = next(iter(DataLoader(dataset, batch_size=32)))
            print(events.shape, labels.shape)
        """
        if load_dataset is None:
            raise ImportError(
                "I2EDataset requires Hugging Face datasets; install it with "
                "`pip install datasets`."
            )
        if kwargs.get("streaming", False):
            raise ValueError("I2EDataset does not support streaming=True")
        self.ds = load_dataset(
            "UESTC-BICS/I2E",
            dataset_name,
            split=split,
            cache_dir=cache_dir,
            **kwargs,
        )
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        item = self.ds[idx]
        event = _unpack_event_data(item)
        label = item["label"]
        if self.transform is not None:
            event = self.transform(event)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return event, label
