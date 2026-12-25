from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "kernel_dot_product",
    "spike_similar_loss",
    "temporal_efficient_training_cross_entropy",
]


@torch.compiler.assume_constant_result
def _kernel_autocast_available(device_type: str) -> bool:
    # Device support is static metadata for each compiled graph.
    return torch.amp.is_autocast_available(device_type)


def kernel_dot_product(
    x: Tensor, y: Tensor, kernel: str = "linear", *args: int | float | Tensor
) -> Tensor:
    r"""
    **API Language** - :ref:`中文 <kernel_dot_product-cn>` | :ref:`English <kernel_dot_product-en>`

    ----

    .. _kernel_dot_product-cn:

    * **中文**

    计算批量数据 ``x`` 和 ``y`` 在核空间的内积。记2个M维tensor分别为 :math:`\boldsymbol{x_{i}}` 和 :math:`\boldsymbol{y_{j}}` ， ``kernel`` 定义了不同形式的内积：

    - ``linear`` ，线性内积， :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}}`。

    - ``polynomial`` ，多项式内积， :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = (\boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}})^{d}`，其中 :math:`d = args[0]`。

    - ``sigmoid`` ，Sigmoid内积， :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{sigmoid}(\alpha \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}})`，其中 :math:`\alpha = args[0]`。

    - ``gaussian`` ，高斯内积， :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{exp}(- \frac{||\boldsymbol{x_{i}} - \boldsymbol{y_{j}}||^{2}}{2\sigma^{2}})` ，其中 :math:`\sigma = args[0]`。

    高斯核的平方距离会截断为非负值，避免浮点舍入使核值超过1。
    未启用 autocast 时，dtype 相同的 FP16/BF16 输入使用 FP32 计算距离；
    其他输入须满足原生矩阵乘法的 dtype 兼容要求。启用 autocast 时，
    可转换的浮点输入对使用 FP32 计算距离。这样可避免丢失单个脉冲差异或
    产生非有限相似度。autocast 下的核结果保留 FP32 精度；否则，FP16/BF16
    结果转换回输入 dtype。在 CPU 和 CUDA 上，FP32 距离在内部以 FP64 计算，
    以减小输入数值很大而距离很小时的相消误差；平方距离接近平方范数的
    FP64 舍入误差时仍可能丢失。FP64 输入的计算方式不变。

    :param x: shape=[N, M]的tensor，看作是N个M维向量
    :type x: torch.Tensor

    :param y: shape=[K, M]的tensor，看作是K个M维向量
    :type y: torch.Tensor

    :param kernel: 计算内积时所使用的核函数
    :type kernel: str

    :param args: 用于计算内积的额外的参数
    :type args: int, float or torch.Tensor

    :return: ret, shape=[N, K]的tensor， ``ret[i][j]`` 表示 ``x[i]`` 和 ``y[j]`` 的内积
    :rtype: torch.Tensor

    :raises ValueError: 当 ``kernel`` 为 ``"gaussian"`` 且 ``sigma <= 0`` 时

    ----

    .. _kernel_dot_product-en:

    * **English**

    Calculate inner product of ``x`` and ``y`` in kernel space. These 2 M-dim tensors are denoted by :math:`\boldsymbol{x_{i}}` and :math:`\boldsymbol{y_{j}}`. ``kernel`` determine the kind of inner product:

    - ``linear`` -- Linear kernel, :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}}`.

    - ``polynomial`` -- Polynomial kernel, :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = (\boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}})^{d}`, where :math:`d = args[0]`.

    - ``sigmoid`` -- Sigmoid kernel, :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{sigmoid}(\alpha \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}})`, where :math:`\alpha = args[0]`.

    - ``gaussian`` -- Gaussian kernel, :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{exp}(- \frac{||\boldsymbol{x_{i}} - \boldsymbol{y_{j}}||^{2}}{2\sigma^{2}})`, where :math:`\sigma = args[0]`.

    Gaussian squared distances are clamped to nonnegative values so rounding cannot make the kernel exceed one.
    Without autocast, matching FP16/BF16 inputs use FP32 distance arithmetic;
    other inputs must satisfy native matrix-multiplication dtype requirements.
    With autocast enabled, eligible floating input pairs use FP32 distance
    arithmetic. This preserves single-spike differences and avoids nonfinite
    similarities. Under autocast, the kernel remains in FP32; otherwise,
    FP16/BF16 results are cast back to the input dtype. On CPU and CUDA, FP32
    distances are computed internally in FP64 to reduce cancellation when inputs
    are large and close; squared distances near the FP64 rounding error of the
    squared norms can still be lost. FP64 arithmetic is unchanged.

    :param x: Tensor of shape=[N, M]
    :type x: torch.Tensor

    :param y: Tensor of shape=[K, M]
    :type y: torch.Tensor

    :param kernel: Type of kernel function used when calculating inner products.
    :type kernel: str

    :param args: Extra parameters for inner product
    :type args: int, float or torch.Tensor

    :return: ret, Tensor of shape=[N, K], ``ret[i][j]`` is inner product of ``x[i]`` and ``y[j]``.
    :rtype: torch.Tensor

    :raises ValueError: if ``kernel`` is ``"gaussian"`` and ``sigma <= 0``
    """
    if kernel == "linear":
        return x.mm(y.t())
    elif kernel == "polynomial":
        d = args[0]
        return x.mm(y.t()).pow(d)
    elif kernel == "sigmoid":
        alpha = args[0]
        return torch.sigmoid(alpha * x.mm(y.t()))
    elif kernel == "gaussian":
        sigma = args[0]
        if sigma <= 0:
            raise ValueError(
                f"sigma must be positive for the Gaussian kernel, but got {sigma}"
            )
        x_dtype = x.dtype
        device_type = x.device.type
        low_precision = (torch.float16, torch.bfloat16)
        castable = (*low_precision, torch.float32)
        autocast_inputs = (
            x_dtype in castable
            and y.dtype in castable
            and _kernel_autocast_available(device_type)
            and torch.is_autocast_enabled(device_type)
        )
        if autocast_inputs or (x_dtype == y.dtype and x_dtype in low_precision):
            x, y = x.float(), y.float()
        with (
            torch.autocast(device_type, enabled=False)
            if autocast_inputs
            else nullcontext()
        ):
            distance_dtype = x.dtype
            # Float32 squared norms cancel when they are much larger than the
            # distance; pairwise differences would need an [N, K, M] tensor.
            use_float64 = x.dtype == y.dtype == torch.float32 and device_type in (
                "cpu",
                "cuda",
            )
            if use_float64:
                x, y = x.double(), y.double()
            x2 = x.square().sum(dim=1)  # shape=[N]
            y2 = y.square().sum(dim=1)  # shape=[K]
            xy = x.mm(y.t())  # shape=[N, K]
            d_xy = x2.unsqueeze(1) + y2.unsqueeze(0) - 2 * xy
            # d_xy[i][j] is the squared Euclidean distance between x[i] and y[j].
            d_xy = d_xy.clamp_min(0)
            if use_float64:
                d_xy = d_xy.float()
            result = torch.exp(-d_xy / (2 * sigma * sigma))
        if not autocast_inputs and distance_dtype != x_dtype:
            return result.to(x_dtype)
        return result
    else:
        raise NotImplementedError


def spike_similar_loss(
    spikes: Tensor,
    labels: Tensor,
    kernel_type: str = "linear",
    loss_type: str = "mse",
    *args: float,
) -> Tensor:
    r"""
    **API Language** - :ref:`中文 <spike_similar_loss-cn>` | :ref:`English <spike_similar_loss-en>`

    ----

    .. _spike_similar_loss-cn:

    * **中文**

    将N个数据输入到输出层有M个神经元的SNN，运行T步，得到shape=[N, M, T]的脉冲。这N个数据的标签为shape=[N, C]的 ``labels``。

    用shape=[N, N]的矩阵 ``sim`` 表示 **实际相似度矩阵**， ``sim[i][j] == 1`` 表示
    数据i与数据j相似，反之亦然。若 ``labels[i]`` 与 ``labels[j]`` 共享至少同一个标签，则
    认为他们相似，否则不相似。

    用shape=[N, N]的矩阵 ``sim_p`` 表示 **输出相似度矩阵** ， ``sim_p[i][j]`` 的取值
    为0到1，值越大表示数据i与数据j的脉冲越相似。

    使用内积来衡量两个脉冲之间的相似性， ``kernel_type`` 是计算内积时，所使用的核函数种类：

    - ``linear`` ，线性内积， :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}}`。

    - ``sigmoid`` ，Sigmoid内积， :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{sigmoid}(\alpha \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}})`，其中 :math:`\alpha = args[0]`。

    - ``gaussian`` ，高斯内积，:math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{exp}(- \frac{||\boldsymbol{x_{i}} - \boldsymbol{y_{j}}||^{2}}{2\sigma^{2}})`，其中 :math:`\sigma = args[0]`。

    当使用Sigmoid或高斯内积时，内积的取值范围均在[0, 1]之间；而使用线性内积时，为了保证内积取值仍然在[0, 1]之间，会进行归一化，按照 :math:`\text{sim}_p[i][j]=\frac{\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}})}{||\boldsymbol{x_{i}}|| · ||\boldsymbol{y_{j}}||}`。

    线性相似度截断到 ``[-1, 1]`` 以修正舍入越界；被截断元素的梯度为零。

    对于相似的数据，根据输入的 ``loss_type`` ，返回度量 ``sim`` 与 ``sim_p`` 差异的损失：

    - ``mse`` -- 返回sim与sim_p的均方误差（也就是l2误差）。

    - ``l1`` -- 返回sim与sim_p的l1误差。

    - ``bce`` -- 返回sim与sim_p的二值交叉熵误差。

    .. note::
        脉冲向量稀疏、离散，最好先使用高斯核进行平滑，然后再计算相似度。

    :param spikes: shape=[N, M, T]，N个数据生成的脉冲
    :type spikes: torch.Tensor

    :param labels: shape=[N, C]，N个数据的标签， ``labels[i][k] == 1`` 表示数据i属于
        第k类，反之亦然，允许多标签。标签应与脉冲位于同一设备；计算时转换为相似度矩阵的浮点数据类型。
    :type labels: torch.Tensor

    :param kernel_type: 使用内积来衡量两个脉冲之间的相似性， ``kernel_type`` 是计算内积时，
        所使用的核函数种类
    :type kernel_type: str

    :param loss_type: 返回哪种损失，可以为'mse', 'l1', 'bce'
    :type loss_type: str

    :param args: 用于计算内积的额外参数

    :return: shape=[1]的tensor，相似损失
    :rtype: torch.Tensor

    ----

    .. _spike_similar_loss-en:

    * **English**

    A SNN consisting M neurons will receive a batch of N input data in each timestep (from 0 to T-1) and output a spike tensor of shape=[N, M, T]. The label is a tensor of shape=[N, C].

    The **groundtruth similarity matrix** ``sim`` has a shape of [N, N]. ``sim[i][j] == 1`` indicates that input i is similar to input j and vice versa. If and only if ``labels[i]`` and ``labels[j]`` have at least one common label, they are viewed as similar.

    The **output similarity matrix** ``sim_p`` has a shape of [N, N]. The value of ``sim_p[i][j]`` ranges from 0 to 1, represents the similarity between output spike from both input i and input j.

    The similarity is measured by inner product of two spikes. ``kernel_type`` is the type of kernel function when calculating inner product:

    - ``linear``, Linear kernel, :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}}`.

    - ``sigmoid``, Sigmoid kernel, :math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{sigmoid}(\alpha \boldsymbol{x_{i}}^{T}\boldsymbol{y_{j}})`, where :math:`\alpha = args[0]`.

    - ``gaussian``, Gaussian kernel，:math:`\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}}) = \mathrm{exp}(- \frac{||\boldsymbol{x_{i}} - \boldsymbol{y_{j}}||^{2}}{2\sigma^{2}})`, where :math:`\sigma = args[0]`.

    When Sigmoid or Gaussian kernel is applied, the inner product naturally lies in :math:`[0, 1]`. To make the value consistent when using linear kernel, the result will be normalized as: :math:`\text{sim}_p[i][j]=\frac{\kappa(\boldsymbol{x_{i}}, \boldsymbol{y_{j}})}{||\boldsymbol{x_{i}}|| · ||\boldsymbol{y_{j}}||}`.

    Linear similarities are clamped to ``[-1, 1]`` to correct rounding overshoot;
    the gradient of a clamped element is zero.

    For similar data, return the specified discrepancy loss between ``sim`` and ``sim_p`` according to ``loss_type``.

    - ``mse`` -- Return the Mean-Square Error (squared L2 norm) between sim and sim_p.

    - ``l1`` -- Return the L1 error between sim and sim_p.

    - ``bce`` -- Return the Binary Cross Entropy between sim and sim_p.

    .. admonition:: Note
        :class: note

        Since spike vectors are usually discrete and sparse, it would be better to apply Gaussian filter first to smooth the vectors before calculating similarities.

    :param spikes: shape=[N, M, T], output spikes corresponding to a batch of N inputs
    :type spikes: torch.Tensor

    :param labels: shape=[N, C], labels of inputs, ``labels[i][k] == 1`` means
        the i-th input belongs to the k-th category and vice versa.
        Multi-label input is allowed. Labels must be on the same device as
        spikes and are converted to the similarity matrix's floating-point dtype.
    :type labels: torch.Tensor

    :param kernel_type: Type of kernel function used when calculating inner
        products. The inner product is the similarity measure of two spikes.
    :type kernel_type: str

    :param loss_type: Type of loss returned. Can be: 'mse', 'l1', 'bce'
    :type loss_type: str

    :param args: Extra parameters for inner product

    :return: shape=[1], similarity loss
    :rtype: torch.Tensor
    """
    spikes = spikes.flatten(start_dim=1)

    sim_p = kernel_dot_product(spikes, spikes, kernel_type, *args)

    if kernel_type == "linear":
        spikes_len = spikes.norm(p=2, dim=1, keepdim=True)
        sim_p = (sim_p / ((spikes_len.mm(spikes_len.t())) + 1e-8)).clamp(-1, 1)

    labels = labels.to(dtype=sim_p.dtype)
    sim = labels.mm(labels.t()).clamp_max(
        1
    )  # labels.mm(labels.t())[i][j]位置的元素表现输入数据i和数据数据j有多少个相同的标签
    # 将大于1的元素设置为1，因为共享至少同一个标签，就认为他们相似

    if loss_type == "mse":
        return F.mse_loss(sim_p, sim)
    elif loss_type == "l1":
        return F.l1_loss(sim_p, sim)
    elif loss_type == "bce":
        return F.binary_cross_entropy(sim_p, sim)
    else:
        raise NotImplementedError


def temporal_efficient_training_cross_entropy(x_seq: Tensor, target: Tensor) -> Tensor:
    r"""
    **API Language** - :ref:`中文 <temporal_efficient_training_cross_entropy-cn>` | :ref:`English <temporal_efficient_training_cross_entropy-en>`

    ----

    .. _temporal_efficient_training_cross_entropy-cn:

    * **中文**

    Temporal efficient training (TET) 交叉熵损失, 是每个时间步的交叉熵损失的平均。

    .. note::

        TET交叉熵是 `Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting <https://openreview.net/forum?id=_XNtisL32jv>`_ 一文提出的。

    :param x_seq: ``shape=[T, N, C, *]`` 的预测值，其中 ``C`` 是类别总数
    :type x_seq: torch.Tensor

    :param target: 所有时间步共享的目标：形状为 ``[N, *]`` 的整数类别索引，
        或形状为 ``[N, C, *]`` 的浮点类别概率；目标不包含时间轴。
        每个类别概率须在 ``[0, 1]`` 内，且沿类别轴求和为1。目标须与 ``x_seq`` 位于同一设备。
        与 :func:`torch.nn.functional.cross_entropy` 一样，本函数不验证概率范围或总和。
    :type target: torch.Tensor

    :return: 损失值
    :rtype: torch.Tensor

    ----

    .. _temporal_efficient_training_cross_entropy-en:

    * **English**

    The temporal efficient training (TET) cross entropy, which is the mean of cross entropy of each time-step.

    .. admonition:: Note
        :class: note

        The TET cross entropy is proposed by `Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting <https://openreview.net/forum?id=_XNtisL32jv>`_.

    :param x_seq: the predicted value with ``shape=[T, N, C, *]``, where ``C`` is the number of classes
    :type x_seq: torch.Tensor

    :param target: targets shared by all time steps: integer class indices of shape ``[N, *]``,
        or floating-point class probabilities of shape ``[N, C, *]``. Do not include a time axis.
        Each class probability must lie in ``[0, 1]`` and sum to one along the class axis.
        Targets must share the device of ``x_seq``. Like
        :func:`torch.nn.functional.cross_entropy`, this function does not validate probability ranges or sums.
    :type target: torch.Tensor

    :return: the temporal efficient training cross entropy
    :rtype: torch.Tensor

    ----

    * **示例代码 | Example**

    .. code-block:: python

        def tet_ce_for_loop_version(x_seq: torch.Tensor, target: torch.Tensor):
            loss = 0.0
            for t in range(x_seq.shape[0]):
                loss += F.cross_entropy(x_seq[t], target)
            return loss / x_seq.shape[0]


        T = 8
        N = 4
        C = 10
        x_seq = torch.rand([T, N, C])
        target = torch.randint(low=0, high=C - 1, size=[N])
        print(
            f"max error = {(tet_ce_for_loop_version(x_seq, target) - temporal_efficient_training_cross_entropy(x_seq, target)).abs().max()}"
        )
        # max error < 1e-6
    """
    # x_seq.shape = [T, N, C, *]
    x_seq = x_seq.transpose(0, 1).transpose(1, 2)  # [N, C, T, *]
    T = x_seq.shape[2]
    if target.dim() == x_seq.dim() - 1:
        # Probability targets: [N, C, *] -> [N, C, T, *].
        target = target.unsqueeze(2)
        target = target.expand(*target.shape[:2], T, *target.shape[3:])
    elif x_seq.dim() == 3:
        # x_seq.shape = [N, C, T]
        # target.shape = [N]
        target = target.unsqueeze(1).repeat(1, T)  # [N, T]
    else:
        # x_seq.shape = [N, C, T, d1, d2, ..., dk]
        # target.shape = [N, d1, d2, ..., dk]
        rep_shape = [1, T]
        rep_shape.extend([1] * (x_seq.dim() - 3))
        target = target.unsqueeze(1).repeat(rep_shape)

    loss = F.cross_entropy(x_seq, target)
    return loss
