# Atlas 性能跟踪

用 [Perfetto](https://ui.perfetto.dev/) 的 Open trace file 打开跟踪 JSON。横轴为采集范围内的相对时间。

| 文件 | 记录范围 |
| --- | --- |
| `atlas-npu.trace.json` | AscendCL 程序测得的初始化、加载、预热、30 次推理与结果校验 |
| `atlas-npu-steady.trace.json` | 同一记录中前 6 次预热后迭代的输入缓冲写入、阻塞推理与结果读取 |
| `atlas-msprof-native.trace.json` | 华为 CANN 5.0.5 `msprof` 原生输出，含 AscendCL、Runtime 和 Task Scheduler |
| `atlas-msprof-aicore.trace.json` | 同一份原生输出的 AI Core 局部，按算子类型排布，事件详情保留原 Stream ID |
| `atlas-cpu-samples.trace.json` | `perf task-clock:u` 对 CPU 基准程序采到的 1,574 个调用栈瞬时采样 |

应用程序使用 `steady_clock` 为阻塞调用计时。板卡运行模式为 `ACL_DEVICE`，输入与输出阶段为设备侧缓冲区写入和读取。华为设备时间线由单独一轮采集导出，统计表中各算子耗时可重叠。CPU 跟踪中的标记是采样点。

```sh
python3 evidence/export_chrome_trace.py timing npu/evidence/measurements.csv evidence/atlas-npu.trace.json
python3 evidence/export_chrome_trace.py timing npu/evidence/measurements.csv evidence/atlas-npu-steady.trace.json --steady-runs 6
python3 evidence/export_chrome_trace.py msprof evidence/atlas-msprof-native.trace.json evidence/atlas-msprof-aicore.trace.json
```

原生采集使用板上的 `toolkit/tools/profiler/bin/msprof`，配置 `--ascendcl=on --runtime-api=on --task-time=on --ai-core=on`。离线解析使用配套的 `msprof.py import`、`msprof.py export timeline` 和 `msprof.py export summary`。设备各算子的时长和 AI Core 计数保存在 `atlas-msprof-operators.csv`，按算子类型汇总的数据保存在 `atlas-msprof-operator-statistics.csv`。
