# 保存训练时的增强图像

使用 JAX 训练脚本 `scripts/train.py`、`scripts/train_best_loss.py` 或
`scripts/train_best_val_loss.py` 时，在原有训练命令中加入：

```bash
--save-augmentation-images
```

不加此参数时默认不保存。该功能支持 `pi05_isaaclab_bar_lora` 及
`pi05_isaaclab_bar_lora_center_crop` 配置，需要单个训练进程。

启用后，开始或恢复训练的第一步保存一组，之后默认每 1000 步随机抽取一个训练样本，分别保存左右相机增强后的 PNG。图像默认保存在：

```text
/model/training_image_samples/<配置名>/<实验名>/
```

文件名包含训练前的步数、批次内的样本编号和相机名。要修改抽样间隔，例如每 2000 步，在命令中额外加入 `--augmentation-image-save-interval=2000`。可以用 `--augmentation-image-save-dir` 修改保存根目录。
