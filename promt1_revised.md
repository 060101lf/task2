我在做一个基于 ViTai 视触觉传感器的机器人插孔任务，请你帮我编写“任务二”的数据采集、特征提取、标定层拟合、弱标签生成和离线数据集构建代码。请直接输出一个可运行的 Python 项目，按文件分块给出，每个文件都要完整代码，不要只给伪代码。

====================
一、任务背景
====================

这是“任务二：基于视触觉感知的插孔接触状态识别与恢复决策数据集构建”。

我当前主要使用手持式 UMI 采集数据，不方便用机械臂大规模采集，因此训练数据主要来自一个固定的 canonical pose。后续在真实部署时，会把实时观测通过转换层映射到这个 canonical pose，再进行状态分类和恢复方向预测。

请你严格围绕这个设定写代码，不要改成端到端控制器，不要改成直接回归机械臂动作。

====================
二、训练时的标准姿态（canonical pose）
====================

训练数据采集时，以 canonical pose 作为**参考语义空间**，而不是逐帧精确可测的固定真值姿态。

请按以下约定设计系统：

1. 夹爪尽量平行于平面
2. 螺丝相对夹爪尽量保持稳定
3. 螺丝主轴定义为 x 轴
4. 与两只夹爪平行的方向为 y 轴
5. 垂直于传感器表面的方向为 z 轴
6. 插入/接触主方向沿 x 轴
7. 当前先只考虑“螺丝”这个物体，不考虑更复杂物体形状

请注意：
- 我当前主要使用手持式 UMI 采集，姿态存在人为噪声
- 不要把 theta、phi 当作必须高精度测得的主流程变量
- 更合适的做法是把它们视为可选记录项或噪声来源，通过标定、特征设计和鲁棒训练吸收

====================
三、必须使用 ViTai SDK
====================

请你基于 ViTai SDK 的使用方式来设计采集代码，要求代码结构兼容以下思路：

1. 通过 ViTai SDK 发现并连接传感器
2. 采集：
   - warped 图像
   - depth map
   - marker 位移相关数据
   - xyz / tracking / slip / force6d 如果可用则预留接口
3. 优先使用 ViTai SDK examples 体现出来的接口风格
4. 代码中要将“采集层”和“特征层”解耦，避免把 SDK 逻辑和数据集逻辑混在一起
5. 如果某些 SDK 数据类型在实际环境中不可用，代码要允许 graceful fallback，不至于整个流程崩溃

注意：
- 我希望你写的是“用 ViTai SDK 实时采集并保存本地数据，然后做离线处理”的代码结构
- 同时也要支持从本地已保存的数据目录重新构建特征和标签
- 不要只写纯离线 mock 代码，也不要只写纯在线可视化 demo

====================
四、SDK 能力与物理设定
====================

请按以下已知约束实现，不要擅自改动：

1. SDK 可提供的主要信息：
   - 深度图 D(u,v)，表示沿 z 方向压入硅胶的深度
   - 二维锚点位移场 (dx, dy)
   - warped 图像
   - marker 图 / tracking 结果（如可用）
   - 可选 6D force/torque（如可用，只做辅助保存，不作为主依赖）
2. 目前没有完整可靠的三维锚点位移，只能确定：
   - 深度图反映 z 方向压入
   - 锚点位移场反映平面内位移
3. 因此不能假设我有精确绝对物理扭矩真值
4. 本项目更强调：
   - 轴向接触/插入状态
   - jammed 的方向判断
   - 后续恢复策略的数据支撑
5. 第一版不把 D_max 和 Area 作为核心特征
   - 我认为 D_max 不够必要
   - Area 更不稳定
   - 所以它们可以计算但不要作为核心训练特征默认启用

====================
五、任务目标
====================

请实现一个项目，用于完成以下事情：

1. 使用 ViTai SDK 在线采集 episode 数据并保存
2. 对每个 episode 离线提取 frame-level 特征
3. 拟合 2x2 标定层，将 raw 等效力矩统一到同一个二维潜空间
4. 支持人工标签和规则弱标签
5. 构建最终用于训练分类器/方向模型的数据表

====================
六、数据集目录设计
====================

请你设计清晰的数据目录结构。建议支持这样的形式：

dataset_root/
  raw/
    episode_0001/
      metadata.json
      timestamps.npy or csv
      warped/
      depth/
      marker_dx/
      marker_dy/
      force6d.csv (optional)
      notes.json (optional)
  processed/
    episode_0001/
      features.parquet
      labels.parquet
      preview/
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
  outputs/
    calib_params.json
    merged_features.parquet
    merged_labels.parquet

你可以自行优化，但一定要：
1. 原始采集数据和处理后数据分开
2. episode 粒度清晰
3. 方便后续训练集/验证集按 episode 划分

====================
七、特征定义（非常重要，必须严格遵守）
====================

请严格按下面定义来实现，不要改成别的坐标语义。

--------------------
1. 核心特征
--------------------

(1) delta_x
- 定义：接触掩码区域内锚点在 x 方向位移的均值
- 作用：作为轴向接触/插入阻力的等效量
- 这是核心特征

(2) m_z_raw
- 定义：由二维锚点位移场构造的等效扭矩
- 公式可写成：
  m_z_raw = sum((Xi - Xc) * dyi - (Yi - Yc) * dxi)
- 其中 (Xc, Yc) 是接触区域几何中心或深度加权中心
- 作用：表征 XY 平面里的“雨刷式/侧摆式”卡死趋势
- 这是核心特征

(3) m_y_raw
- 定义：由深度图构造的 XOZ 平面“跷跷板式”倾斜代理
- 可由以下量线性组合得到：
  - delta_D_x：沿 x 方向的深度梯度
  - CoP_x：深度加权中心在 x 轴上的偏移
- 可写为：
  m_y_raw = alpha * delta_D_x + beta * CoP_x
- alpha、beta 要做成配置项
- 作用：表征 XOZ 平面里的倾斜/卡死趋势
- 这是核心特征

(4) CoP_x
- 定义：深度加权中心在 x 方向的位置
- 可作为 m_y_raw 的组成项，也可单独保存

(5) CoP_y
- 定义：深度加权中心在 y 方向的位置
- 可选保存

--------------------
2. 短时动态特征
--------------------

请支持基于滑动窗口提取：

- delta_abs_m_y
- delta_abs_m_z
- delta_delta_x

即：
- |m_y| 的变化率
- |m_z| 的变化率
- delta_x 的变化率

窗口长度做成配置项，例如 3 / 5 / 7 帧可选。

--------------------
3. 几何先验
--------------------

请保存并传递：

- L：螺丝伸出长度
- r：螺丝半径
- theta：可选记录项；若能粗略估计，可保存为触觉图中的面内偏角
- phi：可选记录项；若能粗略估计，可保存为相对 canonical pose 的滚转偏差
- notes：人工备注
- label_hints：可选标签提示

其中：
- L 和 r 用于后续训练与恢复策略
- theta、phi 允许缺失、为空或仅为粗略观察值
- 不要让主流程依赖 theta、phi 必须高精度存在

--------------------
4. 辅助保存但不作为主依赖的量
--------------------

如果 ViTai SDK 可提供，就保存：
- Fx, Fy, Fz
- Mx, My, Mz
- slip state
- xyz/vector
- marker origin/current/offset

但这些只能作为辅助分析或交叉验证，不能让主流程依赖它们必须存在。

--------------------
5. 明确说明
--------------------

第一版不要把以下量作为默认核心训练特征：
- D_max
- Area

它们可以保存，但默认不要纳入核心特征列表。

====================
八、转换层（非常重要）
====================

请实现一个独立的 transform 模块，用于把原始观测变换到 canonical pose 对应的表示。

要求按这个顺序：

--------------------
1. 近似 2D 图像与位移场对齐（可选）
--------------------

- 如果 metadata 或图像分析能提供可用的 theta 估计，则支持将深度图绕 -theta 近似旋转到标准朝向
- 若 theta 缺失或不可靠，允许跳过这一步，不要让整个流程失败
- 若做旋转，也将每个锚点位移向量 (dx, dy) 同步绕 -theta 旋转
- 请把这一步写成独立函数/类，并允许 graceful fallback

--------------------
2. raw 等效力矩计算
--------------------

从对齐后的深度图和位移场提取：
- m_y_raw
- m_z_raw
- delta_x
- CoP_x, CoP_y

--------------------
3. 标定层
--------------------

我希望用一个 2x2 线性层把 [m_y_raw, m_z_raw]^T 统一到同一个二维潜空间。

请实现：
- 自由空间零偏估计
- 方差/尺度归一化
- 2x2 标定矩阵 W
- 偏置 b

形式为：
  m_bar = normalize(m_raw)
  m_cal = W * m_bar + b

请把：
- mu0
- sigma0
- W
- b
保存成 json 或 npz

--------------------
4. canonical 语义对齐层
--------------------

考虑到当前主要是手持 UMI 采集，phi 往往难以高精度测量，因此：

- 不要把基于 phi 的 yz 平面精确旋转补偿写成主流程强依赖
- 请将这一层设计成“可选辅助对齐”
- 若 metadata 中存在可靠 phi，可提供一个可选函数：
  [m_y_canon, m_z_canon]^T = R(-phi) [m_y_cal, m_z_cal]^T
- 若 phi 缺失或不可靠，则直接令：
  m_y_canon = m_y_cal
  m_z_canon = m_z_cal

最终输出：
- m_y_canon
- m_z_canon

请注意：
- 这里的 canonical pose 更应理解为统一语义空间
- 不要求逐帧精确几何反演

====================
九、标签定义（一定要明确实现）
====================

请在代码中明确支持以下标签体系。

--------------------
1. phase 标签
--------------------

phase ∈ {
  free,
  surface_contact,
  inserting,
  jammed
}

含义：
- free：未接触
- surface_contact：已接触平面/孔口区域，正在搜索或滑动
- inserting：已入孔并继续插入
- jammed：发生卡死/楔入，需要恢复

--------------------
2. event 标签
--------------------

event ∈ {
  none,
  hole_entry,
  jam_onset,
  jam_release
}

含义：
- none：无事件
- hole_entry：发生入孔事件
- jam_onset：发生卡死触发
- jam_release：解卡成功并恢复正常插入

--------------------
3. jammed 扩展标签
--------------------

仅在 phase == jammed 时激活：

(1) dir_label
- 补偿方向标签
- 优先支持 4 类：
  +y, -y, +z, -z
- 代码中预留扩展到 8 类：
  +y+z, +y-z, -y+z, -y-z

(2) severity
- 卡死严重度
- 支持离散 3 级：
  low, medium, high
- 也可兼容数值型

--------------------
4. 标签来源
--------------------

必须同时支持两种方式：

(1) 人工标签读取
- 从 json/csv 读取每帧或每段区间标签
- 对 event 类标签，建议支持“区间标注 + 自动对齐”

(2) 规则弱标签生成
- 基于 delta_x、|m_y_canon|、|m_z_canon| 和滑动窗口生成
- 论文中的 jam/hole entry 检测思想是“阈值 + 连续窗口”
- 请用这种思路实现弱标签工具

对于 dir_label，请不要依赖“由机械臂恢复动作反推”：
- 当前没有机械臂恢复轨迹可供稳定反推
- 请支持以下来源：
  1. 人工方向标注
  2. 基于 m_y_canon / m_z_canon 符号和主导轴的规则弱标签
  3. 由标定数据提供的方向语义约束

请注意：
- 第一版不要把 D_max/Area 作为 jam 核心判据
- 可基于 delta_x 与 |m_y|、|m_z| 的组合来做弱标签
- 第一版允许部分 jam 样本没有 dir_label

====================
十、标定层拟合工具
====================

请单独实现一个拟合脚本，例如：

python fit_calibration.py --input ./dataset/calib --output ./outputs/calib_params.json

要求：
1. 使用以下标定数据：
   - free_space
   - pure_y_pos
   - pure_y_neg
   - pure_z_pos
   - pure_z_neg
   - 推荐再支持 4 个对角方向：
     - mix_ypos_zpos
     - mix_ypos_zneg
     - mix_yneg_zpos
     - mix_yneg_zneg
2. 先拟合自由空间零偏和尺度
3. 再拟合 2x2 标定层：
   m_cal = W * m_bar + b
4. 监督目标以“方向语义标签”为主，而不是绝对物理扭矩真值
5. 请把“8 方向标定”与“方向模型最终输出类别数”解耦：
   - 标定层可以使用 8 个方向约束二维空间几何
   - 方向模型第一版仍默认 4 类
6. 可用最小二乘或带方向原型约束的方式拟合
7. 输出：
   - mu0
   - sigma0
   - W
   - b

====================
十一、采集脚本要求
====================

请实现一个基于 ViTai SDK 的在线采集脚本，例如：
python collect_episode.py --output ./dataset/raw/episode_0001 --config ./config.yaml

要求：
1. 能连接 ViTai 传感器
2. 支持实时显示 warped/depth/marker 等可视化
3. 支持按键开始/停止录制
4. 每帧保存：
   - 时间戳
   - depth
   - warped
   - marker 位移相关数据
   - force6d（如果有）
5. 保存 metadata.json，包括：
   - episode_id
   - L
   - r
   - theta（可选，允许为空）
   - phi（可选，允许为空）
   - notes
   - label hints（可选）

请注意：
- theta、phi 允许缺失或仅为粗略记录
- 不要让后续数据构建主流程依赖它们必须精确存在

====================
十二、离线构建脚本要求
====================

请实现一个总的数据构建脚本，例如：
python build_dataset.py --input ./dataset/raw --output ./dataset/processed --calib ./outputs/calib_params.json

要求：
1. 遍历 raw episodes
2. 提取每帧特征
3. 应用 transform
4. 生成 features.parquet
5. 合并人工标签或弱标签
6. 生成 labels.parquet
7. 最后生成 merged_features.parquet 和 merged_labels.parquet

====================
十三、项目文件要求
====================

请至少输出这些文件，每个都要完整代码：

- config.py
- vitai_device.py
- collect_episode.py
- io_utils.py
- transforms.py
- feature_extractor.py
- labeling.py
- fit_calibration.py
- build_dataset.py
- utils.py
- README.md

如有必要，你可以再增加：
- schemas.py
- visualization.py
- weak_label_rules.py

====================
十四、实现要求
====================

1. 必须使用 Python
2. 优先依赖：
   - numpy
   - pandas
   - scipy
   - opencv-python
   - scikit-learn
   - pydantic 或 dataclasses
3. 代码要完整、可运行、结构清晰
4. 每个文件都要有必要注释
5. 不要只讲思路，我要完整代码
6. 不要把任务改成端到端动作回归
7. 不要把 D_max 和 Area 作为核心默认特征
8. 请在输出代码前，先用简短文字说明你理解的系统设计
9. 然后按文件逐个输出完整代码
10. 最后给 README 风格的运行说明

请严格按照以上要求生成代码。