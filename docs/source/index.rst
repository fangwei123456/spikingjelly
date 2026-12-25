SpikingJelly 文档 | Documentation
************************************

.. only:: html

   :ref:`中文 <index>` | :ref:`English <index_en>` | :ref:`参考资料 / Reference <reference>`

.. _spikingjelly:
.. _index:

中文文档
###################################

惊蜇（`SpikingJelly <https://github.com/fangwei123456/spikingjelly>`__）是一个基于
`PyTorch <https://pytorch.org/>`_ 的脉冲神经网络（SNN）深度学习框架。

版本说明
----------------
自 ``0.0.0.0.14`` 版本开始，包括 ``clock_driven`` 和 ``event_driven`` 在内的模块被重命名了，请参考教程 :doc:`./tutorials/cn/migrate_from_legacy`。

V2 版本更新记录见 :doc:`./changelog`。

不同版本文档的地址（其中 `latest` 是开发版）：

- `zero <https://spikingjelly.readthedocs.io/zh_CN/zero/>`__

- `0.0.0.0.4 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.4/>`__

- `0.0.0.0.6 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.6/>`__

- `0.0.0.0.8 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.8/>`__

- `0.0.0.0.10 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.10/>`__

- `0.0.0.0.12 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.12/>`__

- `0.0.0.0.14 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.14/>`__

- `latest <https://spikingjelly.readthedocs.io/zh_CN/latest/>`__

安装
----------------

在已激活的虚拟环境中使用 uv；V2 要求 Python >= 3.11、Torch >= 2.6。请先安装适合设备的
`PyTorch <https://pytorch.org/get-started/locally/>`__。

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - 安装方式
      - 命令
    * - PyPI 发布版
      - ``uv pip install spikingjelly``
    * - PyPI 先行版
      - ``uv pip install --pre spikingjelly``
    * - 可选 Triton（缺少时）
      - ``uv pip install "spikingjelly[triton]"``
    * - 最新源码开发版
      - ``uv pip install git+https://github.com/fangwei123456/spikingjelly.git``

原生 CUDA（需要工具链，对应 V2 版本发布到 PyPI 后可用）：

.. code-block:: bash

    SJ_BUILD_NATIVE_CUDA=1 uv pip install \
      --no-build-isolation --no-binary spikingjelly \
      --reinstall-package spikingjelly --no-cache "spikingjelly>=2.0.0"

前置条件、决策图、其他可选依赖及排查方法见 :doc:`/tutorials/cn/install`。
尚未发布的改动请安装源码开发版。

上手教程
----------------------

.. toctree::
    :maxdepth: 2

    /tutorials/cn/index

引用和出版物
-------------------------
如果您在自己的工作中用到了惊蜇(SpikingJelly)，您可以按照下列格式进行引用：

.. code-block::

    @article{
    doi:10.1126/sciadv.adi1480,
    author = {Wei Fang  and Yanqi Chen  and Jianhao Ding  and Zhaofei Yu  and Timothée Masquelier  and Ding Chen  and Liwei Huang  and Huihui Zhou  and Guoqi Li  and Yonghong Tian },
    title = {SpikingJelly: An open-source machine learning infrastructure platform for spike-based intelligence},
    journal = {Science Advances},
    volume = {9},
    number = {40},
    pages = {eadi1480},
    year = {2023},
    doi = {10.1126/sciadv.adi1480},
    URL = {https://www.science.org/doi/abs/10.1126/sciadv.adi1480},
    eprint = {https://www.science.org/doi/pdf/10.1126/sciadv.adi1480},
    abstract = {Spiking neural networks (SNNs) aim to realize brain-inspired intelligence on neuromorphic chips with high energy efficiency by introducing neural dynamics and spike properties. As the emerging spiking deep learning paradigm attracts increasing interest, traditional programming frameworks cannot meet the demands of the automatic differentiation, parallel computation acceleration, and high integration of processing neuromorphic datasets and deployment. In this work, we present the SpikingJelly framework to address the aforementioned dilemma. We contribute a full-stack toolkit for preprocessing neuromorphic datasets, building deep SNNs, optimizing their parameters, and deploying SNNs on neuromorphic chips. Compared to existing methods, the training of deep SNNs can be accelerated 11×, and the superior extensibility and flexibility of SpikingJelly enable users to accelerate custom models at low costs through multilevel inheritance and semiautomatic code generation. SpikingJelly paves the way for synthesizing truly energy-efficient SNN-based machine intelligence systems, which will enrich the ecology of neuromorphic computing. Motivation and introduction of the software framework SpikingJelly for spiking deep learning.}}

使用惊蜇(SpikingJelly)的出版物可见于 :doc:`./publications` 。

许可证
-------------------------
SpikingJelly 的项目许可证为
`Apache-2.0 <https://github.com/fangwei123456/spikingjelly/blob/master/LICENSE>`_。
第三方归属与许可条款汇总于
`LICENSES/NOTICE <https://github.com/fangwei123456/spikingjelly/blob/master/LICENSES/NOTICE>`_。
适用范围与历史许可证见
`许可证指南 <https://github.com/fangwei123456/spikingjelly/blob/master/LICENSES/README.md>`_。

项目信息
-------------------------
北京大学信息科学技术学院数字媒体所媒体学习组 `Multimedia Learning Group <https://pkuml.org/>`_ 和 `鹏城实验室 <https://www.pcl.ac.cn/>`_ 是SpikingJelly的主要负责机构。

.. image:: ./_static/logo/pku.png
    :width: 20%

.. image:: ./_static/logo/pcl.png
    :width: 20%

SpikingJelly主要由以下开发者开发维护：

**2024.07~现在:** `黄一凡 <https://github.com/AllenYolk>`_, `薛鹏 <https://github.com/PengXue0812>`_

**2019.12~2024.06:** `方维 <https://github.com/fangwei123456>`_, `陈彦骐 <https://github.com/Yanqi-Chen>`_, `丁健豪 <https://github.com/DingJianhao>`_, `陈鼎 <https://github.com/lucifer2859>`_, `黄力炜 <https://github.com/Grasshlw>`_

全体贡献者名单可见于 `贡献者 <https://github.com/fangwei123456/spikingjelly/graphs/contributors>`_ 。

友情链接
-------------------------
* `脉冲神经网络相关博客 <https://www.cnblogs.com/lucifer1997/tag/SNN/>`_
* `脉冲强化学习相关博客 <https://www.cnblogs.com/lucifer1997/tag/SNN-RL/>`_
* `神经形态计算软件框架LAVA相关博客 <https://www.cnblogs.com/lucifer1997/p/16286303.html>`_
* `btorch <https://github.com/Criticality-Cognitive-Computation-Lab/btorch>`_

.. _welcome-to-spikingjelly-s-documentation:
.. _index_en:

English documentation
############################################

`SpikingJelly <https://github.com/fangwei123456/spikingjelly>`__ is a deep learning
framework for spiking neural networks (SNNs) built on `PyTorch <https://pytorch.org/>`_.

.. _notification:

Version notes
----------------
Version ``0.0.0.0.14`` renamed several modules, including ``clock_driven`` and
``event_driven``. See :doc:`./tutorials/en/migrate_from_legacy`.

See :doc:`./changelog` for the V2 release changelog.

Documentation by version (``latest`` tracks development builds):

- `zero <https://spikingjelly.readthedocs.io/zh_CN/zero/>`__

- `0.0.0.0.4 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.4/#index-en>`__

- `0.0.0.0.6 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.6/#index-en>`__

- `0.0.0.0.8 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.8/#index-en>`__

- `0.0.0.0.10 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.10/#index-en>`__

- `0.0.0.0.12 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.12/#index-en>`__

- `0.0.0.0.14 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.14/#index-en>`__

- `latest <https://spikingjelly.readthedocs.io/zh_CN/latest/#index-en>`__

Installation
----------------

Use uv in an activated virtual environment. V2 requires Python >= 3.11 and
Torch >= 2.6. First install the appropriate
`PyTorch <https://pytorch.org/get-started/locally/>`__ for your device.

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Install
      - Command
    * - PyPI release
      - ``uv pip install spikingjelly``
    * - PyPI pre-release
      - ``uv pip install --pre spikingjelly``
    * - Optional Triton (if missing)
      - ``uv pip install "spikingjelly[triton]"``
    * - Latest development source
      - ``uv pip install git+https://github.com/fangwei123456/spikingjelly.git``

Native CUDA (requires a toolchain; available after the corresponding V2 PyPI release):

.. code-block:: bash

    SJ_BUILD_NATIVE_CUDA=1 uv pip install \
      --no-build-isolation --no-binary spikingjelly \
      --reinstall-package spikingjelly --no-cache "spikingjelly>=2.0.0"

See :doc:`/tutorials/en/install` for prerequisites, decision diagrams, other
extras and troubleshooting. Unreleased changes require the development source.

Tutorials
------------------------

.. toctree::
    :maxdepth: 2

    /tutorials/en/index

Citation
-------------------------

If you use SpikingJelly in your work, please cite it as follows:

.. code-block::

    @article{
    doi:10.1126/sciadv.adi1480,
    author = {Wei Fang  and Yanqi Chen  and Jianhao Ding  and Zhaofei Yu  and Timothée Masquelier  and Ding Chen  and Liwei Huang  and Huihui Zhou  and Guoqi Li  and Yonghong Tian },
    title = {SpikingJelly: An open-source machine learning infrastructure platform for spike-based intelligence},
    journal = {Science Advances},
    volume = {9},
    number = {40},
    pages = {eadi1480},
    year = {2023},
    doi = {10.1126/sciadv.adi1480},
    URL = {https://www.science.org/doi/abs/10.1126/sciadv.adi1480},
    eprint = {https://www.science.org/doi/pdf/10.1126/sciadv.adi1480},
    abstract = {Spiking neural networks (SNNs) aim to realize brain-inspired intelligence on neuromorphic chips with high energy efficiency by introducing neural dynamics and spike properties. As the emerging spiking deep learning paradigm attracts increasing interest, traditional programming frameworks cannot meet the demands of the automatic differentiation, parallel computation acceleration, and high integration of processing neuromorphic datasets and deployment. In this work, we present the SpikingJelly framework to address the aforementioned dilemma. We contribute a full-stack toolkit for preprocessing neuromorphic datasets, building deep SNNs, optimizing their parameters, and deploying SNNs on neuromorphic chips. Compared to existing methods, the training of deep SNNs can be accelerated 11×, and the superior extensibility and flexibility of SpikingJelly enable users to accelerate custom models at low costs through multilevel inheritance and semiautomatic code generation. SpikingJelly paves the way for synthesizing truly energy-efficient SNN-based machine intelligence systems, which will enrich the ecology of neuromorphic computing. Motivation and introduction of the software framework SpikingJelly for spiking deep learning.}}


Publications using SpikingJelly are recorded in :doc:`./publications`.

License
-------------------------
SpikingJelly's project license is
`Apache-2.0 <https://github.com/fangwei123456/spikingjelly/blob/master/LICENSE>`_.
Third-party attributions and license terms are collected in
`LICENSES/NOTICE <https://github.com/fangwei123456/spikingjelly/blob/master/LICENSES/NOTICE>`_.
Scope and historical licenses are described in the
`license guide <https://github.com/fangwei123456/spikingjelly/blob/master/LICENSES/README.md>`_.

About
-------------------------
`Multimedia Learning Group, Institute of Digital Media (NELVT), Peking University <https://pkuml.org/>`_ and `Peng Cheng Laboratory <http://www.szpclab.com/>`_ are the main institutions behind the development of SpikingJelly.

.. image:: ./_static/logo/pku.png
    :width: 20%

.. image:: ./_static/logo/pcl.png
    :width: 20%

SpikingJelly has been developed and maintained by multiple main developers over time.

**2024.07~Now:** `Yifan Huang <https://github.com/AllenYolk>`_, `Peng Xue <https://github.com/PengXue0812>`_

**2019.12~2024.06**: `Wei Fang <https://github.com/fangwei123456>`_, `Yanqi Chen <https://github.com/Yanqi-Chen>`_, `Jianhao Ding <https://github.com/DingJianhao>`_, `Ding Chen <https://github.com/lucifer2859>`_, `Liwei Huang <https://github.com/Grasshlw>`_

The list of contributors can be found at `contributors <https://github.com/fangwei123456/spikingjelly/graphs/contributors>`_.

Related projects
-------------------------
* `btorch <https://github.com/Criticality-Cognitive-Computation-Lab/btorch>`_

.. _reference:

参考资料 | Reference
###################################

.. toctree::
   :maxdepth: 1

   /APIs/spikingjelly
   changelog
   publications
   贡献指南 | Contributing <https://github.com/fangwei123456/spikingjelly/blob/master/CONTRIBUTING.md>
