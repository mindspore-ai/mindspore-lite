mindspore_lite.Profiler
=======================

.. py:class:: mindspore_lite.Profiler(output, aic_metrics="PipeUtilization", profiler_level=1, hccl=False, l2=False)

    `Profiler` 类用于采集Ascend推理的性能（profiling）数据。

    与 `[ascend_context] profiling_config_file` 配置方式不同，`Profiler` 直接调用CANN的性能采集接口，采集窗口由Python侧显式开启和关闭，因此一个窗口可以覆盖任意多个模型、任意多轮推理；采集数据按CANN profiling原始格式写入 `output` 目录，可直接用msprof或MindStudio Insight解析。该类也支持 ``with`` 语句：进入代码块时开启采集窗口，退出代码块时等价于调用 :func:`mindspore_lite.Profiler.stop` 将数据落盘。

    该类与推理后端无关：ACL离线路径与GE在线路径使用同一个进程级采集会话。同一进程内同时只允许存在一个开启采集的 `Profiler` 实例。

    `Profiler` 与 `[ascend_context] profiling_config_file` 最终落在同一个进程级采集会话上，两者不能同时使用。若已通过配置文件开启采集，`Profiler` 的 :func:`mindspore_lite.Profiler.start` 会报错并提示移除该配置。

    `Profiler` 仅支持Ascend环境。未安装或未正确配置CANN时，构造对象会抛出异常，不影响 `mindspore_lite` 的导入与其他后端的使用。

    参数：
        - **output** (str) - profiling数据的落盘目录。目录不存在时会自动创建。
        - **aic_metrics** (str，可选) - AICore指标类型。选项有 ``"ArithmeticUtilization"`` 、 ``"PipeUtilization"`` 、 ``"Memory"`` 、 ``"MemoryL0"`` 、 ``"ResourceConflictRatio"`` 、 ``"MemoryUB"`` 和 ``"None"`` 。默认值：``"PipeUtilization"``。
        - **profiler_level** (int，可选) - 采集开关的简写组合，用于快速选择常用的采集项组合，默认值：``1``。``0`` 表示采集ACL接口与task时间（掩码 ``0x003`` ），``1`` 表示在其基础上增加AICore指标（``0x007`` ），``2`` 表示再增加runtime接口（``0x107`` ），``3`` 表示再增加L2 Cache、AICPU与msprofTx（``0x19F`` ）。构造阶段的掩码按如下顺序确定：先取 `profiler_level` 对应的掩码，`hccl` 或 `l2` 取值为 ``True`` 时在该掩码上按位或，取值为 ``False`` 时不会清除 `profiler_level` 已经包含的位，例如 ``profiler_level=3`` 时L2位始终开启，如需关闭请通过 :func:`mindspore_lite.Profiler.set_mask` 显式置为 ``False`` 。需要精确控制采集项时，请使用 :func:`mindspore_lite.Profiler.set_mask` 。
        - **hccl** (bool，可选) - 是否采集HCCL通信数据，多卡场景使用。取值为 ``True`` 时在当前掩码上置位；取值为 ``False`` 时不改变 `profiler_level` 已包含的位。HCCL位不在任何 `profiler_level` 中，因此 ``hccl=True`` 总能生效。默认值：``False``。
        - **l2** (bool，可选) - 是否采集L2 Cache数据。取值为 ``True`` 时在当前掩码上置位；``profiler_level=3`` 时该位已置位，此时取值不影响掩码；取值为 ``False`` 也不会清除已置位的L2位。默认值：``False``。

    异常：
        - **TypeError** - `output` 或 `aic_metrics` 不是str类型，或 `profiler_level` 不是int类型，或 `hccl` 、 `l2` 不是bool类型。
        - **ValueError** - `aic_metrics` 或 `profiler_level` 取值不在支持范围内，或 `output` 无法作为目录使用。
        - **RuntimeError** - 无法加载CANN的profiling库，通常表示Ascend环境未正确配置，例如未执行 ``source ${ASCEND_HOME_PATH}/set_env.sh`` 。

    .. py:method:: close()

        关闭采集窗口。

        与 :func:`mindspore_lite.Profiler.stop` 的行为一致，区别在于会一次性关闭所有嵌套的采集窗口。关闭后可以重新调用 :func:`mindspore_lite.Profiler.start` ，但建议为新一轮采集创建新的 `Profiler` 实例。

        异常：
            - **RuntimeError** - CANN的采集接口调用失败。此时进程级采集会话标记仍会被释放，可以重新调用 :func:`mindspore_lite.Profiler.start` 。

    .. py:method:: device_ids
        :property:

        获取要采集的设备编号列表。

        未调用 :func:`mindspore_lite.Profiler.set_device_ids` 时，返回环境变量 ``ASCEND_RT_VISIBLE_DEVICES`` 中的设备编号，该变量未设置时返回 ``[0]`` 。

        返回：
            list[int]，设备编号列表。

    .. py:method:: mask
        :property:

        获取当前生效的采集掩码。

        初始值由构造参数 `profiler_level` 、 `hccl` 、 `l2` 决定，之后每次调用 :func:`mindspore_lite.Profiler.set_mask` 都会逐项按位覆盖它。可在调用 :func:`mindspore_lite.Profiler.start` 之前读取该属性，确认最终的采集项。

        返回：
            int，当前生效的采集掩码。

    .. py:method:: output
        :property:

        获取profiling数据的落盘目录，返回规范化后的绝对路径。

        返回：
            str，落盘目录的绝对路径。

    .. py:method:: set_device_ids(device_ids)

        设置要采集的设备编号。

        建议在 :func:`mindspore_lite.Profiler.start` 之前调用：采集窗口在创建时固定设备列表，窗口开启期间调用不会报错，但只对下一次 :func:`mindspore_lite.Profiler.start` 打开的新窗口生效，当前窗口仍使用打开时的设备列表。

        一个采集窗口的device列表必须一次给全，不支持在采集中途追加设备。

        参数：
            - **device_ids** (Union[int, list[int], tuple[int]]) - 要采集的设备编号。传入单个int时等价于只包含该编号的列表，重复的编号只采集一次，例如 ``[0, 1]`` 、 ``(0, 1)`` 、 ``0`` 。未调用该接口时，默认取环境变量 ``ASCEND_RT_VISIBLE_DEVICES`` 中的设备编号，该变量未设置时默认值为 ``[0]``。

        异常：
            - **TypeError** - `device_ids` 既不是int，也不是list或tuple，或其中的元素不是int。bool类型会被拒绝。
            - **ValueError** - `device_ids` 为空，或包含负数。

    .. py:method:: set_mask(**options)

        按采集项逐项开启或关闭采集。

        支持的采集项有 ``acl_api`` （采集ACL接口调用）、 ``task_time`` （采集task执行时间）、 ``aicore_metrics`` （采集AICore指标，具体指标由构造参数 `aic_metrics` 决定）、 ``aicpu`` （采集AICPU算子数据）、 ``l2`` （采集L2 Cache数据）、 ``hccl`` （采集HCCL通信数据）、 ``training_trace`` （采集训练迭代轨迹数据）、 ``msproftx`` （采集msprofTx打点数据，需要在业务代码中自行打点）、 ``runtime_api`` （采集runtime接口调用）与 ``task_time_l0`` （采集L0级别的task时间，开启后算子级字段为 ``N/A`` ）。这些采集项与构造参数中的 `profiler_level` 表达的是同一组采集掩码位。

        建议在 :func:`mindspore_lite.Profiler.start` 之前调用：采集窗口在创建时固定掩码，窗口开启期间调用不会报错，但只对下一次打开的采集窗口生效。调用后按采集项逐位覆盖当前掩码，``True`` 表示置位、``False`` 表示清位，未指定的采集项沿用调用前的取值，可以多次调用。一次调用中只要有一个采集项不合法，本次调用不会生效。未调用该接口时，采集项由构造参数 `profiler_level` 、 `hccl` 和 `l2` 决定。

        参数：
            - **options** (dict) - 采集项名称到bool的映射，例如 ``acl_api=False`` 。 ``True`` 表示开启， ``False`` 表示关闭。

        异常：
            - **TypeError** - 某个采集项的取值不是bool类型。
            - **ValueError** - 采集项名称不在支持范围内。

    .. py:method:: start()

        开启一个采集窗口。

        可重复调用：在窗口未关闭时再次调用只做嵌套计数，复用当前窗口；窗口关闭后再次调用会重新开启一个采集窗口。

        异常：
            - **RuntimeError** - 当前进程内已存在其他采集会话。例如另一个 `Profiler` 实例正在采集、已通过 `[ascend_context] profiling_config_file` 开启采集，或进程被外部msprof工具占用。
            - **RuntimeError** - CANN的采集接口调用失败。

    .. py:method:: stop()

        关闭采集窗口并将数据落盘。

        该接口内部会依次停止采集、销毁采集配置并结束采集会话，返回时数据已完整写入 `output` 目录，可直接用msprof解析。

        在没有开启窗口时调用不会报错，只会打印一条告警。窗口内的嵌套调用遵循“最外层才真正收尾”的规则。

        异常：
            - **RuntimeError** - CANN的采集接口调用失败。此时进程级采集会话标记仍会被释放，可以重新调用 :func:`mindspore_lite.Profiler.start` 。

