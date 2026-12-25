from copy import deepcopy
from typing import Callable

import torch
import torch.nn as nn

from .. import layer

__all__ = [
    "OTTTSpikingVGG",
    "ottt_spiking_vgg11",
    "ottt_spiking_vgg11_ws",
    "ottt_spiking_vgg13",
    "ottt_spiking_vgg13_ws",
    "ottt_spiking_vgg16",
    "ottt_spiking_vgg16_ws",
    "ottt_spiking_vgg19",
    "ottt_spiking_vgg19_ws",
    "ottt_spiking_vggws",
]

# modified by https://github.com/pytorch/vision/blob/main/torchvision/models/vgg.py


class Scale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


def _projection_layers(projection, neuron, kwargs):
    if neuron in (layer.OTTTLIF, layer.DPETLIF):
        return [neuron(projection, **deepcopy(kwargs))]
    return [projection, neuron(**deepcopy(kwargs))]


class OTTTSpikingVGG(nn.Module):
    def __init__(
        self,
        cfg: list[int | str],
        weight_standardization: bool = True,
        num_classes: int = 1000,
        init_weights: bool = True,
        spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF,
        light_classifier: bool = True,
        drop_rate: float = 0.0,
        **kwargs: object,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <OTTTSpikingVGG-cn>` | :ref:`English <OTTTSpikingVGG-en>`

        ----

        .. _OTTTSpikingVGG-cn:

        * **中文**

        按单步处理 ``[N, 3, H, W]`` 图像，输出 ``[N, num_classes]``。默认将每个
        隐藏投影与其 LIF 配对，末层线性读出不积累迹。独立序列间调用 ``reset_net``。

        :param cfg: VGG 网络配置
        :type cfg: list[int | str]
        :param weight_standardization: 是否使用权重标准化
        :type weight_standardization: bool
        :param num_classes: 分类类别数
        :type num_classes: int
        :param init_weights: 是否初始化权重
        :type init_weights: bool
        :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
        :type spiking_neuron: Callable[..., torch.nn.Module]
        :param light_classifier: 是否使用轻量分类器
        :type light_classifier: bool
        :param drop_rate: Dropout 比率
        :type drop_rate: float
        :param kwargs: 传给 ``spiking_neuron`` 的参数。``fc_hw`` 指定轻量分类器的池化输出边长，
            省略或为 ``None`` 时默认为 1。
        :type kwargs: dict
        :raises ValueError: 当 ``light_classifier=False`` 且 ``fc_hw`` 不为 ``None`` 时

        ----

        .. _OTTTSpikingVGG-en:

        * **English**

        Process one ``[N, 3, H, W]`` image batch and return ``[N, num_classes]``.
        Each hidden projection is paired with its LIF by default. The final linear
        readout has no trace. Call ``reset_net`` between independent sequences.

        :param cfg: VGG network configuration
        :type cfg: list[int | str]
        :param weight_standardization: Whether to use weight standardization
        :type weight_standardization: bool
        :param num_classes: Number of classes for classification
        :type num_classes: int
        :param init_weights: Whether to initialize weights
        :type init_weights: bool
        :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
            Plain neuron factories receive keyword arguments only.
        :type spiking_neuron: Callable[..., torch.nn.Module]
        :param light_classifier: Whether to use a lightweight classifier
        :type light_classifier: bool
        :param drop_rate: Dropout rate
        :type drop_rate: float
        :param kwargs: Neuron arguments and ``fc_hw``, the pooled side length for the
            lightweight classifier (1 if omitted or ``None``).
        :type kwargs: dict
        :raises ValueError: If ``fc_hw`` is not ``None`` and ``light_classifier=False``
        """
        super().__init__()
        # fc_hw sizes the classifier only; keep it out of the neuron kwargs.
        fc_hw = kwargs.pop("fc_hw", None)
        if fc_hw is not None and not light_classifier:
            raise ValueError(
                "fc_hw only sizes the lightweight classifier; the full classifier "
                "uses a fixed 7x7 pooling."
            )
        self.fc_hw = 1 if fc_hw is None else fc_hw
        self.neuron = spiking_neuron
        self.features = self.make_layers(
            cfg=cfg,
            weight_standardization=weight_standardization,
            neuron=spiking_neuron,
            drop_rate=drop_rate,
            **kwargs,
        )
        if light_classifier:
            self.classifier = nn.Sequential(
                layer.AdaptiveAvgPool2d((self.fc_hw, self.fc_hw)),
                layer.Flatten(1),
                layer.Linear(512 * (self.fc_hw**2), num_classes),
            )
        else:
            Linear = layer.WSLinear if weight_standardization else layer.Linear
            ws_scale = 2.74 if weight_standardization else 1.0
            self.classifier = nn.Sequential(
                layer.AdaptiveAvgPool2d((7, 7)),
                layer.Flatten(1),
                *_projection_layers(Linear(512 * 7 * 7, 4096), spiking_neuron, kwargs),
                Scale(ws_scale),
                layer.Dropout(),
                *_projection_layers(Linear(4096, 4096), spiking_neuron, kwargs),
                Scale(ws_scale),
                layer.Dropout(),
                layer.Linear(4096, num_classes),
            )
        if init_weights:
            self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <ottt-vgg-forward-cn>` | :ref:`English <ottt-vgg-forward-en>`

        ----

        .. _ottt-vgg-forward-cn:

        * **中文**

        推进一个时间步，更新神经元状态。默认配对层仅在训练时推进迹。

        :param x: 与模型同设备的浮点图像，形状为 ``[N, 3, H, W]``。
        :type x: torch.Tensor
        :return: 当前步分类分数，形状为 ``[N, num_classes]``，类型和设备由读出层决定。
        :rtype: torch.Tensor

        ----

        .. _ottt-vgg-forward-en:

        * **English**

        Advance neuron states by one step. Default pairs update traces only in training.

        :param x: Floating images of shape ``[N, 3, H, W]`` on the model device.
        :type x: torch.Tensor
        :return: Current logits of shape ``[N, num_classes]`` with the readout dtype and device.
        :rtype: torch.Tensor
        """
        return self.classifier(self.features(x))

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, layer.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, layer.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, layer.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def make_layers(
        cfg: list[int | str],
        weight_standardization: bool = True,
        neuron: Callable[..., nn.Module] = layer.OTTTLIF,
        drop_rate: float = 0.0,
        **kwargs: object,
    ) -> nn.Sequential:
        r"""
        **API Language** - :ref:`中文 <ottt-vgg-layers-cn>` | :ref:`English <ottt-vgg-layers-en>`

        ----

        .. _ottt-vgg-layers-cn:

        * **中文**

        按配置构建单步特征提取器，每个卷积有独立的神经元状态。

        :param cfg: 输出通道数序列，``"M"`` 和 ``"A"`` 分别插入最大池化与平均池化。
        :type cfg: list[int | str]
        :param weight_standardization: 默认启用权重标准化和脉冲缩放。
        :type weight_standardization: bool
        :param neuron: 使用 ``layer.OTTTLIF`` （默认）或 ``layer.DPETLIF`` 配对。普通工厂单独创建神经元。
        :type neuron: Callable[..., torch.nn.Module]
        :param drop_rate: 每个卷积块后的丢弃概率，默认 0。
        :type drop_rate: float
        :param kwargs: 传给各层神经元工厂的关键字参数。
        :type kwargs: dict
        :return: 接收三通道批量图像的单步特征提取器。
        :rtype: torch.nn.Sequential

        ----

        .. _ottt-vgg-layers-en:

        * **English**

        Build single-step features with independent neuron states per convolution.

        :param cfg: Output channels, with ``"M"`` for max pooling and ``"A"`` for average pooling.
        :type cfg: list[int | str]
        :param weight_standardization: Enable weight standardization and spike scaling (default True).
        :type weight_standardization: bool
        :param neuron: Pair with ``layer.OTTTLIF`` (default) or ``layer.DPETLIF``. Plain factories build a
            separate neuron after each convolution.
        :type neuron: Callable[..., torch.nn.Module]
        :param drop_rate: Dropout probability after each convolution block. Default 0.
        :type drop_rate: float
        :param kwargs: Keyword arguments passed to each neuron factory.
        :type kwargs: dict
        :return: Single-step feature extractor for batches of three-channel images.
        :rtype: torch.nn.Sequential
        """
        layers = []
        in_channels = 3
        Conv2d = layer.WSConv2d if weight_standardization else layer.Conv2d
        for v in cfg:
            if v == "M":
                layers += [layer.MaxPool2d(kernel_size=2, stride=2)]
            elif v == "A":
                layers += [layer.AvgPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = Conv2d(in_channels, v, kernel_size=3, padding=1)
                layers.extend(_projection_layers(conv2d, neuron, kwargs))
                if weight_standardization:
                    layers += [Scale(2.74)]
                in_channels = v
                if drop_rate > 0.0:
                    layers += [layer.Dropout(drop_rate)]
        return nn.Sequential(*layers)


cfgs = {
    "A": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "B": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "D": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        "M",
    ],
    "E": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        512,
        "M",
    ],
    "S": [64, 128, "A", 256, 256, "A", 512, 512, "A", 512, 512],
}


def _spiking_vgg(cfg, weight_standardization, spiking_neuron, **kwargs):
    return OTTTSpikingVGG(
        cfg=cfgs[cfg],
        weight_standardization=weight_standardization,
        spiking_neuron=spiking_neuron,
        **kwargs,
    )


def ottt_spiking_vggws(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vggws-cn>` | :ref:`English <ottt_spiking_vggws-en>`

    ----

    .. _ottt_spiking_vggws-cn:

    * **中文**

    构造用于 OTTT 训练的带权重标准化 Spiking VGG。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数和分类器的 ``fc_hw``
    :type kwargs: dict
    :return: Spiking VGG（带权重标准化），用于 OTTT 训练
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vggws-en:

    * **English**

    Construct a weight-standardized Spiking VGG for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron`` and ``fc_hw`` for
        the classifier
    :type kwargs: dict
    :return: Weight-standardized Spiking VGG for OTTT
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("S", True, spiking_neuron, light_classifier=True, **kwargs)


def ottt_spiking_vgg11(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg11-cn>` | :ref:`English <ottt_spiking_vgg11-en>`

    ----

    .. _ottt_spiking_vgg11-cn:

    * **中文**

    构造用于 OTTT 训练的 Spiking VGG-11。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: Spiking VGG-11
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg11-en:

    * **English**

    Construct Spiking VGG-11 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Spiking VGG-11
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("A", False, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg11_ws(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg11_ws-cn>` | :ref:`English <ottt_spiking_vgg11_ws-en>`

    ----

    .. _ottt_spiking_vgg11_ws-cn:

    * **中文**

    构造用于 OTTT 训练的带权重标准化 Spiking VGG-11。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: 带权重标准化的 Spiking VGG-11
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg11_ws-en:

    * **English**

    Construct a weight-standardized Spiking VGG-11 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Weight-standardized Spiking VGG-11
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("A", True, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg13(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg13-cn>` | :ref:`English <ottt_spiking_vgg13-en>`

    ----

    .. _ottt_spiking_vgg13-cn:

    * **中文**

    构造用于 OTTT 训练的 Spiking VGG-13。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: Spiking VGG-13
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg13-en:

    * **English**

    Construct Spiking VGG-13 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Spiking VGG-13
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("B", False, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg13_ws(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg13_ws-cn>` | :ref:`English <ottt_spiking_vgg13_ws-en>`

    ----

    .. _ottt_spiking_vgg13_ws-cn:

    * **中文**

    构造用于 OTTT 训练的带权重标准化 Spiking VGG-13。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: 带权重标准化的 Spiking VGG-13
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg13_ws-en:

    * **English**

    Construct a weight-standardized Spiking VGG-13 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Weight-standardized Spiking VGG-13
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("B", True, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg16(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg16-cn>` | :ref:`English <ottt_spiking_vgg16-en>`

    ----

    .. _ottt_spiking_vgg16-cn:

    * **中文**

    构造用于 OTTT 训练的 Spiking VGG-16。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: Spiking VGG-16
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg16-en:

    * **English**

    Construct Spiking VGG-16 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Spiking VGG-16
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("D", False, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg16_ws(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg16_ws-cn>` | :ref:`English <ottt_spiking_vgg16_ws-en>`

    ----

    .. _ottt_spiking_vgg16_ws-cn:

    * **中文**

    构造用于 OTTT 训练的带权重标准化 Spiking VGG-16。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: 带权重标准化的 Spiking VGG-16
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg16_ws-en:

    * **English**

    Construct a weight-standardized Spiking VGG-16 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Weight-standardized Spiking VGG-16
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("D", True, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg19(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg19-cn>` | :ref:`English <ottt_spiking_vgg19-en>`

    ----

    .. _ottt_spiking_vgg19-cn:

    * **中文**

    构造用于 OTTT 训练的 Spiking VGG-19。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: Spiking VGG-19
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg19-en:

    * **English**

    Construct Spiking VGG-19 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Spiking VGG-19
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("E", False, spiking_neuron, light_classifier=False, **kwargs)


def ottt_spiking_vgg19_ws(
    spiking_neuron: Callable[..., nn.Module] = layer.OTTTLIF, **kwargs: object
) -> OTTTSpikingVGG:
    r"""
    **API Language** - :ref:`中文 <ottt_spiking_vgg19_ws-cn>` | :ref:`English <ottt_spiking_vgg19_ws-en>`

    ----

    .. _ottt_spiking_vgg19_ws-cn:

    * **中文**

    构造用于 OTTT 训练的带权重标准化 Spiking VGG-19。

    :param spiking_neuron: ``layer.OTTTLIF`` （默认）和 ``layer.DPETLIF`` 接收投影。普通工厂只接收关键字参数。
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: 传给 ``spiking_neuron`` 的关键字参数
    :type kwargs: dict
    :return: 带权重标准化的 Spiking VGG-19
    :rtype: OTTTSpikingVGG

    ----

    .. _ottt_spiking_vgg19_ws-en:

    * **English**

    Construct a weight-standardized Spiking VGG-19 for OTTT training.

    :param spiking_neuron: ``layer.OTTTLIF`` (default) and ``layer.DPETLIF`` receive the projection.
        Plain neuron factories receive keyword arguments only.
    :type spiking_neuron: Callable[..., torch.nn.Module]
    :param kwargs: Keyword arguments for ``spiking_neuron``
    :type kwargs: dict
    :return: Weight-standardized Spiking VGG-19
    :rtype: OTTTSpikingVGG
    """

    return _spiking_vgg("E", True, spiking_neuron, light_classifier=False, **kwargs)
