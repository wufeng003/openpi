# Bar 推理注意力图

这项功能针对 JAX 版 `pi05_isaaclab_bar_lora`。开启后，每次模型预测保存第 18 层、第 10 次去噪计算中，动作 token 对图像 token 的多头平均注意力。

启用 `--save-attention` 时，全部计划回合正常完成后，会统一为每个回合生成一张总图：每行是一次预测，左、右相机分别放在左右两列，预测按编号从上到下排列。评估中断时不会自动合并，已保存的原始文件仍会保留。某个回合的总图生成失败时会记录错误，并继续处理其他回合。运行中的评估程序需要重启后才会使用这一功能。

每次启动评估都会新建一个独立的 `evaluation_日期_时间_唯一编号` 文件夹。该文件夹下，每次预测各占一个目录，目录名标明回合和本回合中的预测次数：

```text
attention_rtc_01/
└── evaluation_20261208_143000_唯一编号/
    ├── rollout_0001/
    │   ├── rollout_0001_prediction_0001/  # 第 1 回合、第 1 次预测
    │   │   ├── left.png                  # 左：原图、第 1 个、第 10 个、前 10 个平均
    │   │   ├── right.png                 # 右：原图、第 1 个、第 10 个、前 10 个平均
    │   │   ├── attention.npz             # 完整权重、模型输入图像及相机掩码
    │   │   └── attention.json            # 回合、预测次数、仿真步数和统计信息
    │   └── rollout_0001_prediction_0002/ # 第 1 回合、第 2 次预测
    └── rollout_0002/
        └── rollout_0002_prediction_0001/ # 第 2 回合、第 1 次预测
```

这里的回合和预测次数均从 **1** 开始。现有评估视频和 `trials.jsonl` 里的 rollout 编号从 0 开始，因此这里的 `rollout_0001` 对应评估结果中的 `rollout_000`。评估结果目录下的 `config.json` 包含 `attention_run_id`，与注意力的 `evaluation_...` 文件夹名一致。

图中使用经过缩放和补边后的模型输入，网格为 16×16。左右两张图的色标在同一次预测内相同，不同预测默认各自缩放；需要比较不同预测的绝对值时请查看 NPZ 和 JSON 中的 `shared_color_max`。注意力是内部权重分布，不能单独证明图中位置对最终动作的因果影响。

## 普通策略服务

在 `/home/zxp/openpi` 下启动，例如：

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py \
  --port 8000 \
  --attention-dir eval_results/attention_normal_01 \
  policy:checkpoint \
  --policy.config pi05_isaaclab_bar_lora \
  --policy.dir checkpoints/pi05_isaaclab_bar_lora/bar_lora_best_val_loss_01/30000
```

然后照常运行 Bar 评估客户端，连接对应端口。时间聚合评估同样使用这个策略服务：每次由模型生成一个动作序列时保存一组图。

## RTC 策略服务

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python examples/isaaclab_bar/eval_isaaclab_bar_rtc.py serve \
  --checkpoint checkpoints/pi05_isaaclab_bar_lora/bar_lora_best_val_loss_01/30000 \
  --port 8002 \
  --attention-dir eval_results/attention_rtc_01
```

RTC 评估端需要连接这个端口。首次无前序动作的预测和后续带引导的预测都会保存图。对于带引导的预测，图展示第 10 次去噪时模型前向计算的注意力，RTC 随后还会对速度施加引导修正。

`--attention-dir` 可以使用已有目录：每次评估自动创建新的 `evaluation_...` 子目录，同一预测目录已存在时会报错，避免覆盖。之前散放的旧文件会保留在原处；旧文件没有记录回合号，不能可靠地自动归类。服务和评估程序都需要重启才能使用新的编号方式。如果其他客户端没有提供回合信息，文件会放在 `untracked_.../rollout_unknown/rollout_unknown_prediction_...`，不会猜测回合号。

第一次预测需要额外的 JAX 编译时间；每次写图也会增加推理延迟，尤其需要注意 RTC 的实时性。开启采集可能因 JAX 编译路径和低精度运算产生小的数值差异，建议在自己的环境中检查动作和延迟。
