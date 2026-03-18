# task2_dataset

任务二的数据采集、标定、特征提取、标签生成与离线数据集构建代码。

这套代码服务于**任务二：接触状态识别与恢复决策中间层**，而不是端到端机器人控制。  
任务二的职责是：

```text
触觉观测 -> 状态/事件判断 -> 恢复方向与步长建议
```

而不是：

```text
触觉观测 -> 直接输出机器人控制动作
```

因此，这个仓库的重点是：

- 采集手持 UMI 条件下的插孔接触过程数据
- 构建 `delta_x / m_y / m_z` 等核心特征
- 在带噪声的 canonical 语义空间中统一样本表达
- 生成 `phase / event / dir_label / severity` 标签
- 形成可用于训练任务二模型的离线表格数据

---

## 1. 当前方法边界

当前版本已经按最新设计边界做了调整：

### 1.1 关于 `theta / phi`

- `theta / phi` 被视为**可选的粗略姿态提示**
- 它们不是主流程必须高精度存在的量
- 若存在，可作为辅助对齐或分析信息
- 若不存在，应允许主流程正常运行
- 不要默认把 `0.0` 当成“可靠测量值”

### 1.2 关于 canonical pose

当前的 canonical pose 不应理解为“逐帧精确测得并严格补偿后的真值姿态”，而应理解为：

- 一套统一的物理/语义坐标约定
- 一个围绕标准姿态采集的数据分布中心
- 一个通过标定、特征设计和鲁棒训练尽量逼近的参考语义空间

在手持 UMI 采集条件下，姿态偏差更合适地被视为**噪声来源**。

### 1.3 关于 `dir_label`

`dir_label` 当前**不默认依赖机械臂恢复动作反推**。  
更现实的来源是：

- 人工方向标注
- 规则弱标签
- 专门方向标定数据提供的语义约束

第一版允许部分 `jammed` 样本没有 `dir_label`。

### 1.4 关于评估边界

任务二主要关注**离线感知与决策指标**，例如：

- `phase` accuracy / macro-F1
- `event` recall
- `dir_label` accuracy（仅限有标签 jam 样本）
- `severity` 一致性
- episode-level split 下的泛化表现

而以下指标更适合任务三或系统联调阶段：

- `recovery success rate`
- `overall task success rate`
- `avg retry count`
- `collision rate`

---

## 2. 代码模块总览

### 2.1 采集相关

- `collect_episode.py`  
  采集单个 episode，并将各类原始数据保存到标准目录

- `vitai_device.py`  
  设备层封装，负责从 UMI / 传感器读取原始帧与辅助信息

- `io_utils.py`  
  文件读写、路径组织、数组落盘、metadata 保存等工具

### 2.2 特征与变换

- `transforms.py`  
  可选近似 2D 对齐、2x2 标定层、canonical 语义对齐等

- `feature_extractor.py`  
  从 depth / marker displacement / metadata 中提取核心特征

- `utils.py`  
  通用数学与辅助函数

### 2.3 标定与数据构建

- `fit_calibration.py`  
  用专门标定数据拟合零偏、尺度和 2x2 标定层

- `build_dataset.py`  
  遍历 raw episodes，提特征、合标签、输出离线表格数据

### 2.4 标签相关

- `weak_label_rules.py`  
  基于规则生成 `phase / event / dir_label / severity` 弱标签

- `labeling.py`  
  合并人工标签和规则标签，支持区间标注与事件自动对齐

### 2.5 配置与数据结构

- `config.py`  
  运行配置、数据路径、采集设置等

- `schemas.py`  
  dataclass / schema 定义，例如 metadata、transform config 等

---

## 3. 核心坐标与特征约定

### 3.1 坐标约定

- 螺丝主轴定义为 `x`
- 与两只夹爪平行的方向定义为 `y`
- 垂直于传感器表面的方向定义为 `z`

### 3.2 核心特征

#### `delta_x`
接触掩码区域内锚点沿 `x` 方向位移的均值。  
它是最核心的轴向接触代理量，用于表征：

- 是否接触
- 是否持续插入
- 是否出现 hole entry 的负跳变

#### `m_z_raw`
由二维锚点位移场构造的等效扭矩代理，用于表征 XY 平面内的偏摆/卡死趋势。

#### `m_y_raw`
由深度梯度与压力中心偏移构造的 XOZ 平面倾斜代理特征：

```text
m_y_raw = alpha * delta_D_x + beta * CoP_x
```

请注意：

- `m_y` 是**代理特征**
- 不要把它写成“严格物理真值力矩”

#### `m_y_canon / m_z_canon`
经过标定和可选语义对齐后得到的特征，供后续分类器和方向模型使用。

### 3.3 几何先验

至少保留：

- `L`：螺丝伸出长度
- `r`：螺丝半径

第一版默认不把 `D_max`、`Area` 作为 jam 核心特征。

---

## 4. 数据目录规范

### 4.1 单个 raw episode 目录

推荐目录如下：

```text
episode_0001/
  metadata.json
  timestamps.csv
  force6d.csv
  slip.csv
  warped/
  depth/
  marker_dx/
  marker_dy/
  marker_img/
  marker_origin/
  marker_current/
  marker_offset/
  xyz/
  raw_img/
  preview/
```

并不是每一项都必须存在，但建议统一按这个模板组织。

### 4.2 各目录含义

- `metadata.json`  
  episode 级元数据

- `timestamps.csv`  
  每帧时间戳

- `force6d.csv`  
  可选。若 SDK 提供，可保存 6D 力/力矩

- `slip.csv`  
  可选。若有滑移检测结果，可保存

- `warped/`  
  预处理后的图像或参考图

- `depth/`  
  深度图序列

- `marker_dx/`, `marker_dy/`  
  锚点位移场的两个分量

- `marker_img/`  
  marker 图像

- `marker_origin/`, `marker_current/`, `marker_offset/`  
  marker 相关辅助信息

- `xyz/`  
  可选三维点信息

- `raw_img/`  
  原始 RGB 或原始相机图像

- `preview/`  
  预览图、调试图

### 4.3 calibration 目录

推荐将标定数据组织为：

```text
calib/
  free_space/
  pure_y_pos/
  pure_y_neg/
  pure_z_pos/
  pure_z_neg/
  mix_ypos_zpos/
  mix_ypos_zneg/
  mix_yneg_zpos/
  mix_yneg_zneg/
```

说明：

- 4 个主轴方向足以支撑 MVP
- 8 个方向更利于约束标定后二维空间的几何结构
- 标定层可以用 8 个方向
- 方向模型第一版仍然可以只输出 4 类

当前代码也兼容旧 mixed 命名，但新数据建议统一使用上面的新命名。

---

## 5. metadata 约定

推荐 `metadata.json` 至少包含：

```json
{
  "episode_id": "episode_0001",
  "L": 18.0,
  "r": 4.0,
  "theta": null,
  "phi": null,
  "notes": "hand-held UMI collection near canonical pose",
  "label_hints": {}
}
```

字段说明：

- `episode_id`：episode 名称
- `L`：螺丝伸出长度
- `r`：螺丝半径
- `theta`：可选。粗略面内偏角提示
- `phi`：可选。粗略滚转偏差提示
- `notes`：文本备注
- `label_hints`：可选标签提示

### 5.1 强烈建议

- `theta / phi` 可以为空
- 缺失时请写 `null` 或直接不写
- 不要在未测量的情况下自动填 `0.0`

---

## 6. 标签定义

### 6.1 `phase`

- `free`
- `surface_contact`
- `inserting`
- `jammed`

### 6.2 `event`

- `none`
- `hole_entry`
- `jam_onset`
- `jam_release`

### 6.3 `dir_label`

第一版建议 4 类：

- `+y`
- `-y`
- `+z`
- `-z`

后续可扩展为 8 类：

- `+y+z`
- `+y-z`
- `-y+z`
- `-y-z`

### 6.4 `severity`

建议第一版 3 级：

- `low`
- `medium`
- `high`

---

## 7. 标签来源策略

### 7.1 `phase`

建议：

- 人工粗标注
- 再用规则做边界精修

### 7.2 `event`

推荐使用：

- 区间标注
- 再自动对齐到精确帧

例如：

- `hole_entry`：在区间内寻找 `delta_x` 最大负跳变点
- `jam_onset`：在区间内寻找 `|m_y|` 或 `|m_z|` 最大上升点
- `jam_release`：寻找从 `jammed` 返回非 jam 的边界点

### 7.3 `dir_label`

当前阶段不要把“机械臂恢复动作反推”作为默认来源。  
更现实的来源是：

- 人工方向标注
- 基于 `m_y_canon / m_z_canon` 主导轴的规则弱标签
- 标定数据提供的方向语义约束

### 7.4 `severity`

可先按规则生成，例如依据：

- `|m_y|, |m_z|` 的幅值
- 分位数阈值
- 或人工经验阈值

---

## 8. 变换与标定逻辑

### 8.1 可选近似 2D 对齐

如果 `theta` 存在且足够可靠，可做近似 2D 对齐。  
如果没有可靠 `theta`，应允许这一步跳过。

### 8.2 2x2 标定层

因为：

- `m_y_raw` 来自深度图
- `m_z_raw` 来自位移场

两者量纲与灵敏度不同，所以不能直接混用。  
需要拟合：

```text
m_cal = W * m_bar + b
```

其中：

- `m_bar` 是去零偏、归一化后的 `[m_y_raw, m_z_raw]`
- `W` 是 2x2 线性层
- `b` 是偏置

### 8.3 canonical 语义对齐

当前版本不把基于 `phi` 的精确旋转补偿当作强前提。

也就是说：

- 若有可靠 `phi`，可以作为可选辅助
- 若没有可靠 `phi`，直接把残差视为噪声

最终目标不是“逐帧精确几何反演”，而是“统一语义空间”。

---

## 9. 推荐工作流

### 9.1 第一步：采集 raw episodes

使用 `collect_episode.py` 采集普通插孔过程数据。

### 9.2 第二步：采集 calibration episodes

采集：

- `free_space`
- `pure_y_pos / pure_y_neg`
- `pure_z_pos / pure_z_neg`

如条件允许，再补：

- `mix_ypos_zpos`
- `mix_ypos_zneg`
- `mix_yneg_zpos`
- `mix_yneg_zneg`

### 9.3 第三步：拟合标定层

用 `fit_calibration.py` 对专门标定数据做拟合。

### 9.4 第四步：准备人工标签

若有人工标签，建议准备：

- `phase` 粗区间
- `event` 区间
- 少量高质量 `dir_label`

### 9.5 第五步：离线构建数据集

运行 `build_dataset.py`，将：

- raw episode
- calibration 参数
- 人工标签
- 规则弱标签

合并成训练表格。

### 9.6 第六步：训练任务二模型

由上游训练代码消费构建后的表格数据。

---

## 10. 典型命令

### 10.1 采集单个 episode

```bash
python3 collect_episode.py \
  --output /path/to/dataset_root/raw/episode_0001 \
  --config ./config.yaml \
  --episode-id episode_0001 \
  --L 18.0 \
  --r 4.0 \
  --notes "UMI hand-held collection"
```

如果确实有粗略姿态提示，也可以额外传入：

```bash
python3 collect_episode.py \
  --output /path/to/dataset_root/raw/episode_0002 \
  --config ./config.yaml \
  --episode-id episode_0002 \
  --L 18.0 \
  --r 4.0 \
  --theta 8.0 \
  --phi -5.0 \
  --notes "rough pose hint only"
```

请注意：

- 这只是粗略提示
- 不应让主流程强依赖它们

### 10.2 拟合标定层

```bash
python3 fit_calibration.py \
  --input /path/to/dataset_root/calib \
  --output /path/to/dataset_root/outputs/calib_params.json
```

当前建议：

- 标定阶段默认关闭 `theta / phi` 对齐
- 直接把手持姿态偏差视为噪声，由标定层与训练鲁棒性吸收

### 10.3 构建离线数据集

```bash
python3 build_dataset.py \
  --input /path/to/dataset_root/raw \
  --output /path/to/dataset_root/processed \
  --calib /path/to/dataset_root/outputs/calib_params.json
```

如果后续支持人工标签文件，也建议以参数形式显式传入。

---

## 11. 配置建议

下面给出一个更完整的示例配置：

```yaml
dataset_root: ./dataset_root

sensor:
  serial_number:
  marker_size: [9, 9]
  output_profile: W240_H240
  video_profile: MJPG_640_360_30

display:
  enabled: true

recording:
  save_raw_img: false
  save_marker_image: true
  save_xyz: true
  save_force6d: true

episode:
  episode_id: episode_0001
  L: 18.0
  r: 4.0
  theta:
  phi:
  notes: hand-held UMI collection near canonical pose
  label_hints: {}

transform:
  use_theta_alignment: false
  use_phi_alignment: false

calibration:
  mixed_name_compat: true
```

---

## 12. 训练/评估边界提醒

这个仓库输出的是**任务二训练数据**，不是最终闭环控制结果。

因此，构建完成后的数据更适合支持以下训练目标：

- `phase` 分类器
- `event` 检测器
- `dir_label` 分类器
- `severity` 分类器
- 规则版或半学习版步长模块

### 12.1 任务二主要指标

建议关注：

- `phase` accuracy / macro-F1
- `event` recall
- `dir_label` accuracy（仅限有标签 jam 样本）
- `severity` 一致性
- 混淆矩阵
- episode-level split 下的泛化表现

### 12.2 不建议放在任务二主指标里的内容

以下更适合任务三或系统联调：

- `recovery success rate`
- `overall task success rate`
- `avg retry count`
- `collision rate`

---

## 13. 常见坑与排错建议

### 13.1 `theta / phi` 缺失导致流程报错

当前代码应允许 `theta / phi` 缺失。  
如果出现相关报错，请检查：

- `metadata.json` 是否写成了 `null`
- 配置中是否错误地强制开启了姿态对齐
- 某些下游代码是否仍假设 `theta / phi` 必然存在

### 13.2 标定目录找不到

如果 `fit_calibration.py` 找不到 mixed 目录，请检查：

- 是否使用了新命名：
  - `mix_ypos_zpos`
  - `mix_ypos_zneg`
  - `mix_yneg_zpos`
  - `mix_yneg_zneg`
- 是否仍混用了旧命名

### 13.3 `dir_label` 样本太少

这是正常情况。  
第一版允许：

- 只有部分 jam 样本有 `dir_label`
- 先把 `phase / event / severity` 做稳
- 后续再逐步补方向标签

### 13.4 event 标签太脏

如果 `event` 标签训练效果差，优先检查：

- 是否把区间标注直接整段展开了
- 是否缺少自动对齐步骤
- `hole_entry` / `jam_onset` 阈值是否过于激进

### 13.5 标定效果不稳定

优先检查：

- 是否混入了过多姿态变化大的样本
- `free_space` 是否足够干净
- 8 方向标定数据是否覆盖均衡
- 是否误用了不可靠的 `theta / phi` 对齐

---

## 14. 推荐迭代路线

### Phase 1：MVP
目标：

- 跑通采集
- 跑通标定
- 跑通 `phase + event`
- 方向模型只做 4 类
- 步长模块用规则版

### Phase 2：完整版
目标：

- 补高质量 `dir_label`
- 完善区间标注自动对齐
- 引入更多 jam 样本
- 完成更稳定的方向分类

### Phase 3：增强版
目标：

- 扩展到 8 类方向
- 引入更好的半学习步长模块
- 与任务三联调，评估闭环收益

---

## 15. 一句话总结

这套代码的核心目标不是“精确恢复每一帧真实 3D 姿态”，而是：

**在手持 UMI 的带噪声采集条件下，把插孔过程中的触觉观测转化成稳定可训练的任务二语义表示，为后续状态识别与恢复决策学习提供可靠数据。**
