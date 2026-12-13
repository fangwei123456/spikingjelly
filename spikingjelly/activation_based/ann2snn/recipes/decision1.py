"""Module-tree conversion of the Qwen3.5 Decision 1.0 hybrid graph."""

from typing import TYPE_CHECKING, Dict, Mapping

import torch
from torch import nn

from spikingjelly.logger import logger

from .base import ModuleConversionRecipe
from .gated_mlp import GatedMLPRecipe

if TYPE_CHECKING:
    from ..converter import ModuleConverter

__all__ = ["Decision1SNNModel", "Decision1SNNRecipe"]


class Decision1SNNModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module, steps: int) -> None:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNModel.__init__-cn>` | :ref:`English <Decision1SNNModel.__init__-en>`

        ----

        .. _Decision1SNNModel.__init__-cn:

        * **中文**

        逐宏脉冲执行 Qwen3.5 Decision 的原生混合 SNN。
        本网络拥有独立的全网调度，模块边界传递累计电流。完整请求按层执行
        因果脉冲轨迹并释放已完成层状态，单步为全局宏脉冲参考。FA 和头部每次调用
        执行各自的两个 32-phase 局部阶段。forward 返回终态，单步和多步
        方法保留跨调用状态；reset 清空状态。输入 token 序列和候选在 T 内固定。

        :param backbone: 已通过原生 recipe 替换子模块的 Qwen3.5 文本主干。
        :type backbone: torch.nn.Module
        :param head: 原生事件候选头。
        :type head: torch.nn.Module
        :param steps: 请求推理的正整数宏脉冲数。
        :type steps: int
        :raises ValueError: steps 不是正整数。

        ----

        .. _Decision1SNNModel.__init__-en:

        * **English**

        Native hybrid Qwen3.5 Decision SNN with global macro-pulse
        scheduling and cumulative-current boundaries. Complete requests execute
        causal trajectories layer by layer and release completed-layer state;
        single steps define the global-macro-pulse reference. Each FA/head invocation
        runs its two 32-phase local stages. forward returns the terminal scores;
        single/multi methods retain state across calls until reset. Token and
        candidate inputs stay fixed within T.

        :param backbone: Qwen3.5 text backbone with natively converted children.
        :type backbone: torch.nn.Module
        :param head: Native event candidate head.
        :type head: torch.nn.Module
        :param steps: Positive request-inference macro-pulse count.
        :type steps: int
        :raises ValueError: steps is not a positive integer.
        """
        super().__init__()
        if type(steps) is not int or steps < 1:
            raise ValueError("Expected a positive macro-pulse count")
        self.backbone, self.head, self.steps = backbone, head, steps
        self._request_inputs = None
        self.last_event_counts = None
        self.eval()

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNModel.reset-cn>` | :ref:`English <Decision1SNNModel.reset-en>`

        ----

        .. _Decision1SNNModel.reset-cn:

        * **中文**

        清空请求绑定及各层的脉冲/逐 token 状态，保留参数和校准。

        ----

        .. _Decision1SNNModel.reset-en:

        * **English**

        Clear request binding and all pulse/token state, retaining
        parameters and calibration.
        """
        self._request_inputs = None
        for layer in self.backbone.layers:
            layer.mlp.reset()
            attention = (
                layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
            )
            attention.reset()
        self.head.calls = 0

    def event_counts(self) -> Dict[str, int]:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNModel.event_counts-cn>` | :ref:`English <Decision1SNNModel.event_counts-en>`

        ----

        .. _Decision1SNNModel.event_counts-cn:

        * **中文**

        返回当前序列实际执行的 FA 端口调用及头部调用次数。

        :return: 层/端口名称到调用次数的映射。
        :rtype: Dict[str, int]

        ----

        .. _Decision1SNNModel.event_counts-en:

        * **English**

        Return actual FA-port and head invocation counts for the
        current pulse sequence.

        :return: Mapping from layer/port names to invocation counts.
        :rtype: Dict[str, int]
        """
        counts = {
            f"{i}/{role}": layer.self_attn.calls
            for i, layer in enumerate(self.backbone.layers)
            if hasattr(layer, "self_attn")
            for role in ("query", "value")
        }
        return dict(counts, head=self.head.calls)

    @torch.no_grad()
    def single_step_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNModel.single_step_forward-cn>` | :ref:`English <Decision1SNNModel.single_step_forward-en>`

        ----

        .. _Decision1SNNModel.single_step_forward-cn:

        * **中文**

        推进一个宏脉冲，保留递推状态并返回本步候选 logits。
        变更请求前须 reset，不支持 KV cache 或 token 位置分段。

        :param input_ids: Long [B,L] 固定请求 token。
        :type input_ids: torch.Tensor
        :param attention_mask: Bool/Long [B,L] 有效 token 掩码。
        :type attention_mask: torch.Tensor
        :param candidate_positions: Long [B,C] 候选末端位置。
        :type candidate_positions: torch.Tensor
        :param candidate_mask: Bool [B,C] 候选有效掩码。
        :type candidate_mask: torch.Tensor
        :param query_positions: Long [B] 查询末端位置。
        :type query_positions: torch.Tensor
        :return: FP32 [B,C] logits，无效候选为负无穷。
        :rtype: torch.Tensor
        :raises ValueError: 训练模式、请求在脉冲间改变或输入几何不合法。

        ----

        .. _Decision1SNNModel.single_step_forward-en:

        * **English**

        Advance one macro-pulse, retain recurrent state and return
        current candidate logits. Reset before changing requests; KV caches and
        token-position segmentation are unsupported.

        :param input_ids: Fixed request tokens, Long [B,L].
        :type input_ids: torch.Tensor
        :param attention_mask: Valid-token mask, Bool/Long [B,L].
        :type attention_mask: torch.Tensor
        :param candidate_positions: Candidate endpoints, Long [B,C].
        :type candidate_positions: torch.Tensor
        :param candidate_mask: Valid-candidate mask, Bool [B,C].
        :type candidate_mask: torch.Tensor
        :param query_positions: Query endpoints, Long [B].
        :type query_positions: torch.Tensor
        :return: FP32 [B,C] logits; invalid candidates are negative infinity.
        :rtype: torch.Tensor
        :raises ValueError: Training mode, request changes, or invalid geometry.
        """
        if (
            self.training
            or input_ids.ndim != 2
            or input_ids.shape != attention_mask.shape
        ):
            raise ValueError("Expected fixed eval [B,L] token inputs")
        inputs = (
            input_ids,
            attention_mask,
            candidate_positions,
            candidate_mask,
            query_positions,
        )
        if self._request_inputs is None:
            self._request_inputs = tuple(x.clone() for x in inputs)
        elif any(
            not torch.equal(a, b)
            for a, b in zip(self._request_inputs, inputs, strict=True)
        ):
            raise ValueError("Reset before changing token or candidate inputs")
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
        batches = torch.arange(input_ids.shape[0], device=hidden.device)
        scores = self.head(
            hidden[batches[:, None], candidate_positions],
            hidden[batches, query_positions],
        )
        return scores.float().masked_fill(~candidate_mask, -float("inf"))

    def multi_step_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNModel.multi_step_forward-cn>` | :ref:`English <Decision1SNNModel.multi_step_forward-en>`

        ----

        .. _Decision1SNNModel.multi_step_forward-cn:

        * **中文**

        对五个输入的 leading T 轴按序单步执行，保留跨 T 分段状态。
        其余轴和 dtype 见 single_step_forward。

        :param input_ids: Long [T,B,L] token。
        :type input_ids: torch.Tensor
        :param attention_mask: [T,B,L] 有效掩码。
        :type attention_mask: torch.Tensor
        :param candidate_positions: Long [T,B,C] 候选位置。
        :type candidate_positions: torch.Tensor
        :param candidate_mask: Bool [T,B,C] 候选掩码。
        :type candidate_mask: torch.Tensor
        :param query_positions: Long [T,B] 查询位置。
        :type query_positions: torch.Tensor
        :return: FP32 [T,B,C] 全部候选前缀 logits。
        :rtype: torch.Tensor
        :raises ValueError: T 为空、各输入的 T 不一致或请求改变。

        ----

        .. _Decision1SNNModel.multi_step_forward-en:

        * **English**

        Execute leading-T slices of the five inputs in order,
        retaining state across T segments. Other axes/dtypes follow single-step.

        :param input_ids: Long [T,B,L] tokens.
        :type input_ids: torch.Tensor
        :param attention_mask: [T,B,L] valid-token masks.
        :type attention_mask: torch.Tensor
        :param candidate_positions: Long [T,B,C] candidate endpoints.
        :type candidate_positions: torch.Tensor
        :param candidate_mask: Bool [T,B,C] candidate masks.
        :type candidate_mask: torch.Tensor
        :param query_positions: Long [T,B] query endpoints.
        :type query_positions: torch.Tensor
        :return: All prefix logits, FP32 [T,B,C].
        :rtype: torch.Tensor
        :raises ValueError: Empty/inconsistent T axes or request changes.
        """
        inputs = (
            input_ids,
            attention_mask,
            candidate_positions,
            candidate_mask,
            query_positions,
        )
        if (
            input_ids.ndim != 3
            or not input_ids.shape[0]
            or any(x.shape[0] != input_ids.shape[0] for x in inputs)
        ):
            raise ValueError("Expected matching nonempty leading T axes")
        return torch.stack(
            [self.single_step_forward(*values) for values in zip(*inputs, strict=True)]
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNModel.forward-cn>` | :ref:`English <Decision1SNNModel.forward-en>`

        ----

        .. _Decision1SNNModel.forward-cn:

        * **中文**

        独立请求执行 steps 个宏脉冲，返回终态，正常或异常退出均 reset。
        参数形状及 dtype 与 single_step_forward 相同。

        :param input_ids: Long [B,L] token。
        :type input_ids: torch.Tensor
        :param attention_mask: [B,L] 有效掩码。
        :type attention_mask: torch.Tensor
        :param candidate_positions: Long [B,C] 候选位置。
        :type candidate_positions: torch.Tensor
        :param candidate_mask: Bool [B,C] 候选掩码。
        :type candidate_mask: torch.Tensor
        :param query_positions: Long [B] 查询位置。
        :type query_positions: torch.Tensor
        :return: FP32 [B,C] 终态 logits。
        :rtype: torch.Tensor

        ----

        .. _Decision1SNNModel.forward-en:

        * **English**

        Run an independent request for steps macro-pulses, return
        terminal scores and reset on both normal and exceptional exits.

        :param input_ids: Long [B,L] tokens.
        :type input_ids: torch.Tensor
        :param attention_mask: [B,L] valid-token masks.
        :type attention_mask: torch.Tensor
        :param candidate_positions: Long [B,C] candidate endpoints.
        :type candidate_positions: torch.Tensor
        :param candidate_mask: Bool [B,C] candidate masks.
        :type candidate_mask: torch.Tensor
        :param query_positions: Long [B] query endpoints.
        :type query_positions: torch.Tensor
        :return: Terminal FP32 [B,C] logits.
        :rtype: torch.Tensor
        """
        self.reset()
        self.last_event_counts = None
        try:
            return self._request_forward(
                input_ids,
                attention_mask,
                candidate_positions,
                candidate_mask,
                query_positions,
            )
        finally:
            self.reset()

    def _request_forward(
        self,
        input_ids,
        attention_mask,
        candidate_positions,
        candidate_mask,
        query_positions,
    ):
        from transformers.masking_utils import (
            create_causal_mask,
            create_recurrent_attention_mask,
        )

        if (
            self.training
            or input_ids.ndim != 2
            or input_ids.shape != attention_mask.shape
        ):
            raise ValueError("Expected eval [B,L] token inputs")
        hidden = self.backbone.embed_tokens(input_ids)
        batch, tokens = input_ids.shape
        positions = (
            torch.arange(tokens, device=hidden.device)
            .view(1, 1, -1)
            .expand(4, batch, -1)
        )
        text_positions = positions[0]
        position_embeddings = self.backbone.rotary_emb(hidden, positions[1:])
        arguments = dict(
            config=self.backbone.config,
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=text_positions,
        )
        masks = dict(
            full_attention=create_causal_mask(**arguments),
            linear_attention=create_recurrent_attention_mask(**arguments),
        )
        trajectory = hidden.unsqueeze(0).expand(self.steps, *hidden.shape)
        counts = {}
        for i, layer in enumerate(self.backbone.layers):
            outputs = []
            for value in trajectory:
                outputs.append(
                    layer(
                        value,
                        position_embeddings=position_embeddings,
                        attention_mask=masks[self.backbone.config.layer_types[i]],
                        position_ids=text_positions,
                        past_key_values=None,
                        use_cache=False,
                    )
                )
            trajectory = torch.stack(outputs)
            layer.mlp.reset()
            if hasattr(layer, "self_attn"):
                counts.update(
                    {
                        f"{i}/{role}": layer.self_attn.calls
                        for role in ("query", "value")
                    }
                )
                layer.self_attn.reset()
            else:
                layer.linear_attn.reset()
        batches = torch.arange(batch, device=hidden.device)
        scores = None
        for value in trajectory:
            normalized = self.backbone.norm(value)
            scores = self.head(
                normalized[batches[:, None], candidate_positions],
                normalized[batches, query_positions],
            )
        self.last_event_counts = dict(counts, head=self.head.calls)
        return scores.float().masked_fill(~candidate_mask, -float("inf"))


class Decision1SNNRecipe(ModuleConversionRecipe):
    def __init__(self, calibration: Mapping[str, object], steps: int = 32) -> None:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNRecipe.__init__-cn>` | :ref:`English <Decision1SNNRecipe.__init__-en>`

        ----

        .. _Decision1SNNRecipe.__init__-cn:

        * **中文**

        将已校准的 Qwen3.5 Decision 主干与候选头转换为原生事件模块。
        校准格式 1 含 mlp_scales、mlp_weights、attention_scales、diagonal、
        attention_weights、delta_scales、fa_scales、head_scales 和 product_basis。
        delta_scales 必须已经包含最终 Conv 阈值。数据和出处核验归调用方。

        :param calibration: 固定阈值、补偿权重、有效事件尺度的映射。
        :type calibration: Mapping[str, object]
        :param steps: 默认 32 的正整数宏脉冲数。
        :type steps: int
        :raises ValueError: 校准格式或 steps 无效。

        ----

        .. _Decision1SNNRecipe.__init__-en:

        * **English**

        Convert a calibrated Qwen3.5 Decision backbone and candidate
        head into native event modules. Format 1 calibration contains mlp_scales,
        mlp_weights, attention_scales, diagonal, attention_weights, delta_scales,
        fa_scales, head_scales and product_basis. Delta scales already include
        effective Conv thresholds. The caller validates data/provenance.

        :param calibration: Fixed thresholds, compensated weights and effective scales.
        :type calibration: Mapping[str, object]
        :param steps: Positive macro-pulse count, default 32.
        :type steps: int
        :raises ValueError: Invalid calibration format or steps.
        """
        if (
            calibration.get("format_version") != 1
            or type(steps) is not int
            or steps < 1
        ):
            raise ValueError("Expected format-1 calibration and positive steps")
        required = {
            "format_version",
            "mlp_scales",
            "mlp_weights",
            "attention_scales",
            "diagonal",
            "attention_weights",
            "delta_scales",
            "fa_scales",
            "head_scales",
            "product_basis",
        }
        if set(calibration) != required:
            raise ValueError("Incomplete or unknown Decision calibration fields")
        self.calibration = dict(calibration)
        self.steps = steps

    def convert_module(
        self, converter: "ModuleConverter", ann: nn.Module
    ) -> Decision1SNNModel:
        r"""
        **API Language** - :ref:`中文 <Decision1SNNRecipe.convert_module-cn>` | :ref:`English <Decision1SNNRecipe.convert_module-en>`

        ----

        .. _Decision1SNNRecipe.convert_module-cn:

        * **中文**

        替换原生子模块并返回全网逐宏脉冲模型，无 forward 补丁或全局注册。

        :param converter: 框架 module-tree 转换器。
        :type converter: ModuleConverter
        :param ann: 含 backbone 和 head 的原始 Qwen3.5 Decision nn.Module，
            其子模块树在转换中被原地消费，转换后不可再作为 ANN 使用。
        :type ann: torch.nn.Module
        :return: 保留 SiLU、连续门控和固定校准的原生混合 SNN。
        :rtype: Decision1SNNModel
        :raises ImportError: 缺少兼容的 Transformers。
        :raises ValueError: 模型与校准几何不匹配。

        ----

        .. _Decision1SNNRecipe.convert_module-en:

        * **English**

        Replace native children and return a global-macro-pulse
        model without forward patches or global registrations.

        :param converter: Framework module-tree converter.
        :type converter: ModuleConverter
        :param ann: Original Qwen3.5 Decision nn.Module with backbone and head.
            Its child tree is consumed in-place and must not be reused as an ANN.
        :type ann: torch.nn.Module
        :return: Native hybrid SNN preserving SiLU, continuous gates and calibration.
        :rtype: Decision1SNNModel
        :raises ImportError: A compatible Transformers installation is unavailable.
        :raises ValueError: Model/calibration geometries disagree.
        """
        try:
            from ._decision1.attention import EventAttention
            from ._decision1.head import PulseHead
            from ._decision1.linear_attention import DeltaAttentionEvents
            from ._decision1.projections import (
                LINEAR_PROJECTIONS,
                SmoothQuantPulseLinear,
            )
        except ImportError as error:
            logger.info("Decision conversion dependency unavailable: {}", error)
            raise ImportError(
                "Decision conversion requires compatible Qwen3.5 Transformers"
            ) from error
        cal = self.calibration
        layers = ann.backbone.layers
        if len(cal["mlp_scales"]) != len(layers) or not len(layers):
            raise ValueError("MLP calibration must cover every decoder layer")
        device = next(ann.parameters()).device
        for index, layer in enumerate(layers):
            key = str(index)
            original = layer.mlp
            weight = cal["mlp_weights"][f"layer{index}"].to(device)
            if (
                weight.shape != original.down_proj.weight.shape
                or weight.dtype != original.down_proj.weight.dtype
            ):
                raise ValueError("Compensated MLP weights disagree with source")
            down = nn.Linear(
                original.down_proj.in_features,
                original.down_proj.out_features,
                bias=False,
                device="meta",
                dtype=weight.dtype,
            )
            down.weight = nn.Parameter(weight, requires_grad=False)
            original.down_proj = down
            scales = cal["mlp_scales"][index]
            layer.mlp = GatedMLPRecipe(
                scales["input"], scales["product"], cal["product_basis"]
            ).convert_module(converter, original)
            full = hasattr(layer, "self_attn")
            attention = layer.self_attn if full else layer.linear_attn
            names = (
                ("q_proj", "k_proj", "v_proj", "o_proj") if full else LINEAR_PROJECTIONS
            )
            projections = {}
            for name in names:
                role = "output" if name in ("o_proj", "out_proj") else "input"
                projections[name] = SmoothQuantPulseLinear(
                    getattr(attention, name),
                    cal["attention_weights"][f"layer{index}.{name}"].to(device),
                    cal["attention_scales"][key][role],
                    cal["diagonal"][key][role],
                    hadamard=True,
                ).eval()
            if full:
                layer.self_attn = EventAttention(
                    attention,
                    projections,
                    cal["fa_scales"][f"{index}/query"],
                    cal["fa_scales"][f"{index}/value"],
                )
            else:
                layer.linear_attn = DeltaAttentionEvents(
                    attention,
                    projections,
                    cal["delta_scales"][key],
                    "snn",
                    event_groups=["conv", "silu", "value_event"],
                ).eval()
        head = PulseHead(
            ann.head,
            [torch.as_tensor(s, device=device) for s in cal["head_scales"]],
            temporal=True,
        ).eval()
        return Decision1SNNModel(ann.backbone, head, self.steps)
