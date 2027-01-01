from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["MemoryInstanceSpec", "MemoryHierarchyConfig"]


@dataclass(frozen=True)
class MemoryInstanceSpec:
    r"""
    **API Language** - :ref:`中文 <MemoryInstanceSpec-cn>` | :ref:`English <MemoryInstanceSpec-en>`

    ----

    .. _MemoryInstanceSpec-cn:

    * **中文**

    描述一个寄存器或存储单元。读写能耗按传输位数除以相应带宽后乘以单价计算。

    :param name: 存储单元名称。
    :type name: str
    :param size_bits: 总容量，单位为位。
    :type size_bits: int
    :param datawidth: 单个数据的位宽。
    :type datawidth: int
    :param r_bw: 每周期可读位数。
    :type r_bw: int
    :param w_bw: 每周期可写位数。
    :type w_bw: int
    :param r_cost: 读取 ``r_bw`` 位的能耗，单位为 pJ。
    :type r_cost: float
    :param w_cost: 写入 ``w_bw`` 位的能耗，单位为 pJ。
    :type w_cost: float

    ----

    .. _MemoryInstanceSpec-en:

    * **English**

    Describe a register or memory bank. Each direction costs the transferred
    bits divided by its bandwidth, multiplied by its unit price.

    :param name: Memory instance name.
    :type name: str
    :param size_bits: Total capacity in bits.
    :type size_bits: int
    :param datawidth: Bits per element.
    :type datawidth: int
    :param r_bw: Bits read per cycle.
    :type r_bw: int
    :param w_bw: Bits written per cycle.
    :type w_bw: int
    :param r_cost: Energy in pJ to read ``r_bw`` bits.
    :type r_cost: float
    :param w_cost: Energy in pJ to write ``w_bw`` bits.
    :type w_cost: float
    """

    name: str
    size_bits: int
    datawidth: int
    r_bw: int
    w_bw: int
    r_cost: float
    w_cost: float


_MEMORY_INSTANCES = {
    "reg_1b": MemoryInstanceSpec(
        "reg_1b", 1, 1, 1, 1, 0.00901 / 7.1 * 2, 0.00901 / 7.1 * 2
    ),
    "reg_16b": MemoryInstanceSpec(
        "reg_16b", 16, 16, 16, 16, 0.14416 / 7.1 * 2, 0.14416 / 7.1 * 2
    ),
    "reg_32b": MemoryInstanceSpec(
        "reg_32b", 32, 32, 32, 32, 0.14416 * 2 / 7.1 * 2, 0.14416 * 2 / 7.1 * 2
    ),
    "sram_fp_conv_in_s": MemoryInstanceSpec(
        "sram_fp_conv_in_s", 18496 * 16, 1, 1, 1, 0.44854798, 0.44854798
    ),
    "sram_fp_conv_in_w": MemoryInstanceSpec(
        "sram_fp_conv_in_w", 18432 * 256, 16, 16, 16, 5.302477904, 5.302477904
    ),
    "sram_fp_conv_out_xi": MemoryInstanceSpec(
        "sram_fp_conv_out_xi", 65536 * 16, 16, 16, 16, 5.792676768, 5.792676768
    ),
    "sram_fp_soma_u": MemoryInstanceSpec(
        "sram_fp_soma_u", 1048576, 16, 256, 256, 92.68282828, 92.68282828
    ),
    "sram_fp_soma_s": MemoryInstanceSpec(
        "sram_fp_soma_s", 262144, 1, 16, 16, 7.176767677, 7.176767677
    ),
    "sram_fp_soma_smask": MemoryInstanceSpec(
        "sram_fp_soma_smask", 65536, 1, 16, 16, 7.176767677, 7.176767677
    ),
    "sram_bp_conv_in_du": MemoryInstanceSpec(
        "sram_bp_conv_in_du", 73984 * 16, 16, 16, 16, 5.792676768, 5.792676768
    ),
    "sram_bp_conv_in_w": MemoryInstanceSpec(
        "sram_bp_conv_in_w", 18432 * 256, 16, 16, 16, 5.302477904, 5.302477904
    ),
    "sram_bp_conv_out_res": MemoryInstanceSpec(
        "sram_bp_conv_out_res", 65536 * 16, 16, 16, 16, 5.792676768, 5.792676768
    ),
    "sram_bp_grad_in_u": MemoryInstanceSpec(
        "sram_bp_grad_in_u", 1048576, 16, 256, 256, 92.68282828, 92.68282828
    ),
    "sram_bp_grad_in_smask": MemoryInstanceSpec(
        "sram_bp_grad_in_smask", 65536, 1, 16, 16, 7.176767677, 7.176767677
    ),
    "sram_bp_grad_in_s": MemoryInstanceSpec(
        "sram_bp_grad_in_s", 65536, 1, 16, 16, 7.176767677, 7.176767677
    ),
    "sram_bp_grad_out_du": MemoryInstanceSpec(
        "sram_bp_grad_out_du", 1048576, 16, 256, 256, 92.68282828, 92.68282828
    ),
    "sram_wg_conv_in_s": MemoryInstanceSpec(
        "sram_wg_conv_in_s", 4624 * 16, 1, 1, 1, 0.44854798, 0.44854798
    ),
    "sram_wg_conv_in_du": MemoryInstanceSpec(
        "sram_wg_conv_in_du", 65536 * 16, 16, 16, 16, 5.792676768, 5.792676768
    ),
    "sram_wg_conv_out_dw": MemoryInstanceSpec(
        "sram_wg_conv_out_dw", 18432 * 256, 16, 16, 16, 5.302477904, 5.302477904
    ),
    "sram_2MB": MemoryInstanceSpec(
        "sram_2MB", 1048576 * 16, 16, 256, 256, 46.976, 45.96
    ),
    "sram_6MB": MemoryInstanceSpec(
        "sram_6MB", 50331648, 16, 256, 256, 458.1830181, 375.0422185
    ),
    "dram": MemoryInstanceSpec("dram", 134217728 * 64, 16, 64, 64, 1300.0, 1300.0),
}


@dataclass
class MemoryHierarchyConfig:
    r"""
    **API Language** - :ref:`中文 <MemoryHierarchyConfig-cn>` | :ref:`English <MemoryHierarchyConfig-en>`

    ----

    .. _MemoryHierarchyConfig-cn:

    * **中文**

    NeuroMC v1 硬件预设配置。``preset_name`` 和 ``technology_nm`` 是固定的
    报告元数据，不是可配置项。

    ----

    .. _MemoryHierarchyConfig-en:

    * **English**

    NeuroMC v1 hardware constants and memory hierarchy. ``preset_name`` and
    ``technology_nm`` are fixed report metadata rather than configuration knobs.
    """

    level_order: tuple[str, str, str, str] = ("dram", "sram", "reg", "noc")
    memory_instances: dict[str, MemoryInstanceSpec] = field(
        default_factory=lambda: dict(_MEMORY_INSTANCES)
    )
    zero_dram_in_paper_energy: bool = True
    zero_noc_in_paper_energy: bool = True
    zero_sram_high_directions: bool = True

    @property
    def preset_name(self) -> str:
        return "neuromc_like_v1"

    @property
    def technology_nm(self) -> int:
        return 32

    def validate(self) -> None:
        required = {
            "reg_1b",
            "reg_16b",
            "reg_32b",
            "sram_fp_conv_in_s",
            "sram_fp_conv_in_w",
            "sram_fp_conv_out_xi",
            "sram_fp_soma_u",
            "sram_fp_soma_s",
            "sram_fp_soma_smask",
            "sram_bp_conv_in_du",
            "sram_bp_conv_in_w",
            "sram_bp_conv_out_res",
            "sram_bp_grad_in_u",
            "sram_bp_grad_in_s",
            "sram_bp_grad_in_smask",
            "sram_bp_grad_out_du",
            "sram_wg_conv_in_s",
            "sram_wg_conv_in_du",
            "sram_wg_conv_out_dw",
            "sram_2MB",
            "sram_6MB",
            "dram",
        }
        missing = sorted(required.difference(self.memory_instances.keys()))
        if missing:
            raise ValueError(f"Missing required NeuroMC memory instances: {missing}.")
