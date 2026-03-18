# task2_dataset

任务二工程分成两层：

1. 上游数据工程  
   负责采集、标定、特征提取、弱标签与离线表格构建。

2. 下游训练工程  
   负责在已经处于 canonical semantic space 的 frame-level 表格上训练：
   - `phase` 分类器
   - `event` 分类器
   - `jammed` 方向分类器
   - 规则/半学习步长模型
   - 推理接口

这符合当前任务二背景文档的边界：

```text
触觉观测 -> 状态/事件判断 -> 恢复方向与步长建议
```

而不是端到端动作回归。

## 当前文件结构

### 上游数据工程

- `collect_episode.py`
- `vitai_device.py`
- `feature_extractor.py`
- `fit_calibration.py`
- `build_dataset.py`
- `labeling.py`
- `weak_label_rules.py`

### 下游训练工程

- `config.py`
- `dataset.py`
- `features.py`
- `models.py`
- `encoders.py`
- `splitters.py`
- `pipelines.py`
- `metrics.py`
- `train_classifier.py`
- `train_direction.py`
- `step_model.py`
- `inference.py`

## 训练输入前提

训练代码默认输入是一张已经完成上游处理的 frame-level 表格：

- 可为 `csv` / `parquet` / `pkl`
- 每行是一帧
- 特征已经是 canonical semantic space 下的特征
- 训练代码不会重复做原始采集和 transform

至少推荐包含：

- `delta_x`
- `m_y_canon`
- `m_z_canon`
- `episode_id`
- `phase`
- `event`

若训练方向模型，还需要：

- `dir_label`

若训练半学习步长模型，可选包含：

- `target_mu`
- `target_sigma`
- `demo_step`

## 训练阶段方法

### 1. 状态分类器

`train_classifier.py` 会分别训练：

- `phase` classifier
- `event` classifier

实现上采用两个独立模型，而不是硬做一个共享多任务头。原因很简单：

- 第一版更稳
- sklearn 直接可跑
- 标签缺失更容易处理

### 2. 方向模型

`train_direction.py` 只在 `jammed` 且有 `dir_label` 的样本上训练。

默认做离散方向分类，不直接回归连续二维补偿向量。

### 3. 步长模块

`step_model.py` 提供两层逻辑：

- 规则版：始终可用
- 半学习版：若数据中有 `target_mu` 或 `demo_step`，就额外拟合 `mu_r`

最终输出：

- `mu_r`
- `sigma_r`
- `r_max`
- `sampled_step`

然后与方向单位向量组合成：

```text
delta_canon = sampled_step * direction_unit_vector
```

## 防泄漏划分

训练和验证采用 `episode_id` 级别划分。

- 同一 episode 不会同时出现在 train / val / test
- 若 episode 很少，代码会安全退化，不会强行切得很碎
- 也支持显式指定 train / val / test episode 列表

## 运行方式

### 1. 训练状态分类器

```bash
python3 train_classifier.py \
  --data /path/to/merged_features_or_training_table.csv \
  --config /path/to/train_config.yaml \
  --output /path/to/outputs
```

### 2. 训练方向模型

```bash
python3 train_direction.py \
  --data /path/to/training_table.csv \
  --config /path/to/train_config.yaml \
  --output /path/to/outputs
```

### 3. 训练步长模型

```bash
python3 step_model.py \
  --data /path/to/training_table.csv \
  --config /path/to/train_config.yaml \
  --output /path/to/outputs
```

### 4. 推理

先准备一条单帧特征 json，例如：

```json
{
  "delta_x": 0.42,
  "m_y_canon": 2.1,
  "m_z_canon": -4.8,
  "CoP_x": 0.3,
  "CoP_y": -0.2,
  "L": 18.0,
  "r": 4.0,
  "consistency_score": 0.9
}
```

然后执行：

```bash
python3 inference.py \
  --outputs /path/to/outputs \
  --input-json /path/to/sample_frame.json \
  --config /path/to/train_config.yaml
```

## 采集提醒

如果你要用 `collect_episode.py` 做真实采集，建议显式传入一个 `.json` 配置文件，而不是临时依赖默认配置。

原因：

- 默认配置里 `auto_calibrate` 和 `auto_background` 是关闭的
- 若传感器没有先完成背景初始化和 marker tracking 初始化，可能会出现：
  - `Background image not initialized`
  - `Marker tracking not initialized`
- 这个项目对 `.json` 配置的解析更稳，现场排障时优先推荐使用 `.json`

推荐最小采集配置 `collect_config.json`：

```json
{
  "sensor": {
    "auto_calibrate": true,
    "auto_background": true,
    "enable_marker_tracking": true
  },
  "display": {
    "enabled": true
  },
  "recording": {
    "save_marker_image": true,
    "save_xyz": true,
    "save_force6d": true,
    "save_slip": true,
    "save_preview": true,
    "save_raw_img": false
  },
  "episode": {
    "object_name": "screw",
    "operator": "grandma"
  }
}
```

示例命令：

```bash
python3 collect_episode.py \
  --config /path/to/collect_config.json \
  --output /path/to/dataset_root/raw/episode_0001 \
  --episode-id episode_0001 \
  --L 18.0 \
  --r 4.0 \
  --notes "manual collection"
```

启动采集前，建议先保证：

- 传感器前方暂时不要接触物体
- 画面保持静止 2 到 3 秒
- 没有别的程序占用同一传感器

### 卡顿时的轻量配置

如果采集已经能跑，但预览明显卡顿，优先减少显示与落盘负担，而不是直接怀疑训练代码。

建议使用更轻量的采集配置：

```json
{
  "sensor": {
    "auto_calibrate": true,
    "auto_background": true,
    "enable_marker_tracking": true
  },
  "display": {
    "enabled": false
  },
  "recording": {
    "save_marker_image": false,
    "save_xyz": false,
    "save_force6d": true,
    "save_slip": true,
    "save_preview": false,
    "save_raw_img": false
  },
  "episode": {
    "object_name": "screw",
    "operator": "grandma"
  }
}
```

建议按这个顺序减负：

- 先关 `save_preview`
- 再关 `save_xyz`
- 再关 `save_marker_image`
- 最后才关 `display.enabled`

正式采集时，若操作者不需要盯屏幕，推荐直接关闭显示，仅保留必要数据通道。

## 输出目录

推荐输出：

```text
outputs/
  classifier/
  direction/
  step_model/
  reports/
  configs/
```

当前脚本已经会至少保存：

- 训练后的 pipeline / model artifact
- label encoder
- feature list
- metrics json
- confusion matrix csv
- `outputs/reports/` 下的运行摘要
- `outputs/configs/` 下的特征与模型配置

## 说明

- 这套训练工程不依赖真实机械臂 SDK
- `map_delta_to_deploy_frame(...)` 只做接口预留
- 当前阶段不学习完整二维补偿向量
- 整体属于“数据驱动感知 + 模型驱动控制”，不是端到端黑箱控制
