# 基于 Atlas 200 DK 的智能宿舍温湿度监测系统

DHT11 接在 Atlas 200 DK 的 40Pin 第 7 针 GPIO0，对应 Linux sysfs GPIO504。板端 C 程序解码传感器帧，Python 服务每 12 秒保存一条有效读数。上报线程从 SQLite 读取待发送记录，通过 MQTT TLS 将属性发往华为云 IoTDA。板端 CSV 可用于查看历史温湿度或进行串行与并行统计。

## 云端设备

| 配置 | 值 |
| --- | --- |
| 华为云区域 | 华北-北京四 |
| IoTDA 实例 | `atlas-dorm-environment`，标准版免费单元 S0 |
| 产品 | `Atlas200DK宿舍温湿度`，MQTT / JSON |
| 节点标识码 | `atlas200dk-a1` |
| 设备接入协议 | MQTTS 8883，设备密钥鉴权 |
| 物模型服务 | `DormEnvironment` |
| 只读属性 | `temperature_c`（°C）、`humidity_pct`（%RH），类型均为 decimal |
| 上报 Topic | `$oc/devices/{device_id}/sys/properties/report`，QoS 1 |

在设备详情页的「设备信息 → 物模型数据」查看最近快照。IoTDA 使用采样时间显示数据，首次联机时板端会先从最早的待发送记录补传。

[Atlas IoTDA 设备详情](https://console.huaweicloud.com/iotdm/?region=cn-north-4#/dm-portal/device/all-device/device-detail/6b0b47bb7f2e6c302fb1ec7a_atlas200dk-a1/information?appId=58811aa4d8a44df89500b8aa1cb06f76&productId=6b0b47bb7f2e6c302fb1ec7a&instanceId=3a751d0b-c461-4e41-9a93-6ac2aa21a4e1)

## Atlas 部署

当前板卡可先 `ssh omen`，再 `ssh root@192.168.1.166`。服务已安装并设为开机启动。程序位于 `/opt/dorm-environment/edge`，本地数据位于 `/var/lib/dorm-environment`。

在新板上部署时，把 `edge/`、`data/` 复制到 `/opt/dorm-environment/`，在板上执行以下命令。采集程序需要 Python 3.6+，上报使用 paho-mqtt 1.6.1。当前板卡沿用前置实验安装的 paho-mqtt，复制到了 `/opt/dorm-environment/vendor/`。

```sh
cd /opt/dorm-environment/edge
gcc -O2 -Wall -Wextra dht_read.c -o dht_read
make
install -d -m 0700 /etc/dorm-environment
install -m 0600 iotda.env.example /etc/dorm-environment/iotda.env
install -m 0644 dorm-environment.service /etc/systemd/system/
```

首次部署时，在 `/etc/dorm-environment/iotda.env` 填写设备接入域名、完整设备 ID 和注册时获取的设备密钥。完成后启用服务。

```sh
systemctl daemon-reload
systemctl enable --now dorm-environment
```

SQLite 保存全部有效样本，并在收到 MQTT PUBACK 后更新对应记录。断连期间采样照常保存，连接恢复后按顺序补传。CSV 在服务启动时由 SQLite 重建，运行期间逐次追加。未配置云端参数时，服务可本地采集。

## 历史图表与并行统计

`data/week8-atlas-history.csv` 包含 12,083 条从第 8 周板端 MQTT 发布日志整理的去重记录，时间列使用 UTC。中期报告的历史图使用这份数据。

在项目目录运行 `python3 -m http.server 18766 --bind 127.0.0.1`，然后打开 [本地历史看板](http://127.0.0.1:18766/cloud/)。可按时间窗口查看温湿度走势和下载历史 CSV。

在 Atlas 上运行下列命令可得到串行与多线程计算结果。

```sh
cd /opt/dorm-environment
./edge/benchmark data/week8-atlas-history.csv 4 1000 10000 100000 1000000
```

程序计算温度和湿度的最小值、最大值、均值和总体标准差。每种规模取 5 次计时的中位数，输出串行耗时、多线程耗时及其比值。计时包含线程创建、等待和合并，CSV 读取与扩展在计时前完成。输入规模超过原始记录数时循环使用观测值，对应输出标记为 `cycled`。此命令输出通用标量与多线程对照。

## Atlas ARM NEON 优化和实测

`benchmark-atlas` 使用两个连续 FP64 数组，提供标量单线程、标量多线程、NEON 单线程和 NEON 多线程四组对照。板卡 CPU 为 Cortex-A55。板端 GCC 7.5 使用 Armv8-A SIMD 指令集和 Cortex-A53 调度选项，配合链接时优化。支持 Cortex-A55 目标的新版本 GCC 可通过 `ATLAS_CPU_FLAGS=-mcpu=cortex-a55` 指定。

```sh
cd /opt/dorm-environment/edge
make benchmark-atlas
./benchmark-atlas --atlas ../data/week8-atlas-history.csv 4 1000 10000 100000 1000000
```

实测计时见 [atlas-neon-timings.csv](evidence/atlas-neon-timings.csv)。以 100 万条记录为例，标量单线程中位耗时为 28.359 ms，NEON 四线程为 7.307 ms，加速比 3.88。火焰图使用同一代码的采样构建，额外保留调试符号与帧指针，构建时关闭 PIE 以便地址解析。使用 `perf record -e task-clock:u -F 997 --call-graph fp` 采样三次后，由 `perf script` 和 `addr2line` 整理为 [折叠调用栈](evidence/atlas-neon-folded.txt)。


## Ascend 310 温湿度趋势分析

[NPU 实现与运行说明](npu/README.md)包含单窗口实时数据分析与 256 窗口历史批处理的板上命令。Ascend 310 执行固定权重滑动卷积并输出温度、湿度的五点均值和九点局部残差。两种模式均已在原版 Atlas 200 DK 上执行。

[Perfetto 时间线说明](evidence/TRACE.md)包含 CPU 真机采样、AscendCL 应用阶段和原生 AI Core 三类跟踪及其来源。
