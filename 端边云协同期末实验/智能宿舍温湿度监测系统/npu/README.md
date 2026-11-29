# Atlas 200 DK 的 Ascend 310 温湿度时序滤波

板端模型以真实温湿度记录为输入，将 32 点窗口转换为 24 个有效中心位置上的温湿度移动均值和局部偏差。单层 1×9 卷积计算四组特征。两个均值核只保留居中的五个权重，两个偏差核计算中心读数减去九点均值。输入和输出采用 NCHW FP32。运行时按 manifest 将反标准化后的输出对齐到原始 CSV 行，湿度偏差以百分点表示。

## 板上运行

部署目录为 `/opt/dorm-environment/npu`。编译脚本使用本板 CANN 5.0.5.alpha001 和 Python 3.7.5。运行和数据准备使用系统 GCC、AscendCL 和 Python 3.6 标准库。两份 OM 分别执行 1 个和 256 个独立窗口。

```bash
cd /opt/dorm-environment/npu
# 对正在采集的读数处理最近一个连续窗口
./run_on_atlas.sh /var/lib/dorm-environment/readings.csv /var/lib/dorm-environment/npu-latest

# 重现历史批量实验。最多允许相邻两次采样相隔 5 秒
MAX_GAP_SECONDS=5 ./run_on_atlas.sh ../data/week8-atlas-history.csv "$PWD/historical-run" 256 30
```

`features.csv` 保存原始读数、五点均值与九点偏差。一次处理至少需要 32 条连续读数。默认相邻间隔上限为 30 秒。窗口使用行序号，按连续采样顺序计算。历史批运行从 729 个合格窗口中均匀选取 256 个窗口，候选窗口步长为 16 条记录。

如需从 ONNX 重新部署，运行 `./atc_compile.sh models/dorm_filter_b256.onnx models/dorm_filter_b256`。使用本地 CSV 生成新 ONNX 需要安装 Python 的 `onnx`。板端入口的 `--input-only` 跳过这一步，复用已生成的 OM。

## 实测证据

[批处理计时与误差](evidence/npu_result.txt)记录了 30 轮同步 `aclmdlExecute`，另有 3 次预热。单批推理中位数为 982.702 微秒，比较 24,576 个输出后的最大归一化绝对误差为 0.000547。Ascend RC 运行模式允许板载 CPU 填充和读取设备缓冲区。计时日志使用同一单调时钟逐次记录调用开始与结束。

[单窗口计时](evidence/batch1-result.txt)用批量输入的首个历史窗口，同样执行 3 次预热和 30 次计时，推理中位数为 752.812 微秒。256 窗口模型每窗口摊销约 3.839 微秒，按同步推理耗时计算的窗口吞吐量约为单窗口模型的 196 倍。当前采集文件也完成了一次[单窗口实测](evidence/live-window-result.txt)，输出了 24 组特征。

[代表性窗口](evidence/representative-window.csv)中，湿度原始值 56%RH 对应五点移动均值 49.3945%RH，中心点高于局部九点均值 9.4434 个百分点。该偏差是供分析的瞬态特征。
