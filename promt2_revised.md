我已经有一个离线构建好的 frame-level 特征数据集，想让你帮我编写“任务二”的训练代码。请直接输出一个完整、可运行的 Python 项目，按文件分块给出，每个文件都要完整代码，不要只给伪代码。

====================
一、任务背景
====================

这是一个基于 ViTai 视触觉传感器的机器人插孔任务。当前任务不是端到端回归机械臂动作，而是采用“感知分层 + 恢复决策分层”的方案：

1. 先进行状态分类
2. jammed 时再预测补偿方向
3. 步长采用规则/半学习方式生成
4. 最终在 canonical pose 下形成补偿向量
5. 后续再由外部控制器把 canonical pose 下的补偿向量映射回实际部署坐标系执行

请你严格围绕这个设计写代码，不要改成端到端控制器，也不要第一版直接回归完整二维补偿向量。

====================
二、训练数据前提
====================

训练数据已经完成上游预处理，因此训练代码默认输入特征已经在 canonical 语义空间下：

1. 二维触觉图和二维锚点位移场可能已经做过近似面内对齐
2. raw 等效力矩已经经过 2x2 标定层统一
3. 若存在可靠 phi，数据中也可能做过辅助 yz 对齐；若不存在，则该部分误差已被视为噪声
4. 因此训练阶段使用的是 canonical pose / canonical semantic space 下的：
   - m_y_canon
   - m_z_canon
   - 以及相关衍生特征

请你不要在训练代码里重复实现采集和原始 transform，只需假设数据表中已有上游处理后的特征。

====================
三、任务二的标签体系（必须严格支持）
====================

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

仅在 phase == jammed 时有效：

(1) is_jammed
- 二值标签
- 可直接由 phase == jammed 得到，也允许数据集中显式提供

(2) dir_label
- 补偿方向标签
- 第一版优先支持 4 类：
  +y, -y, +z, -z
- 代码中预留扩展到 8 类：
  +y+z, +y-z, -y+z, -y-z

请注意：
- 不要假设 dir_label 必然来自“机械臂恢复动作反推”
- 训练代码应兼容以下情况：
  1. dir_label 来自人工标注
  2. dir_label 来自规则弱标签
  3. 部分 jammed 样本没有 dir_label

(3) severity
- jam 严重度
- 支持离散 3 级：
  low, medium, high
- 也允许数值化版本，如 0/1/2 或 [0,1]

====================
四、总训练目标
====================

请实现一个完整工程，至少包含下面三个模块。

--------------------
模块 A：状态分类器
--------------------

目标：
- 识别 phase
- 或同时识别 phase + event

建议：
- 第一版优先实现一个多任务方案，至少支持：
  - phase classifier
  - event classifier
- 如果你认为分开训练更稳，也可以实现为两个独立模型，但需要解释原因

--------------------
模块 B：补偿方向模型
--------------------

目标：
- 只在 jammed 样本上训练
- 输入 canonical pose 下的方向相关特征
- 输出 dir_label

要求：
- 第一版优先做离散方向分类
- 不要第一版直接回归连续二维向量
- 但请在代码结构中预留以后扩展到连续单位向量回归的接口

--------------------
模块 C：步长模块
--------------------

目标：
- 第一版不要直接回归完整二维补偿向量
- 采用“方向学习 + 规则/半学习步长”
- 输出步长分布参数或直接返回一个采样器

要求：
- 至少实现两个版本：
  1. 纯规则版
  2. 半学习版

最终输出应支持：
- mu_r
- sigma_r
- r_max
- sampled_step
- delta_canon = sampled_step * direction_unit_vector

====================
五、输入数据约定
====================

假设我已经有一个表格数据文件（csv 或 parquet），每一行是一帧，至少包含以下列。请在代码中将特征列配置化，方便我增删。

--------------------
1. 分类器特征候选
--------------------

核心建议特征：

- delta_x
- abs_m_y_canon
- abs_m_z_canon
- delta_abs_m_y
- delta_abs_m_z
- delta_delta_x
- CoP_x
- L
- r

可选辅助特征：
- CoP_y
- Fx
- Fy
- Fz
- Mx
- My
- Mz
- consistency_score

注意：
- 第一版不要把 D_max 和 Area 当作默认核心特征
- 如果你愿意，代码里可以支持配置启用，但默认关闭

--------------------
2. 方向模型特征候选
--------------------

建议使用：

- m_y_canon
- m_z_canon
- CoP_x
- CoP_y
- L
- r

若存在则可加入：
- Fy
- Fz
- consistency_score

注意：
- 方向模型必须保留 m_y_canon 和 m_z_canon 的符号信息
- 不要只喂绝对值

--------------------
3. 步长模块特征候选
--------------------

建议使用：

- abs_m_y_canon
- abs_m_z_canon
- severity
- L
- r
- consistency_score

可选：
- delta_x
- CoP_x

--------------------
4. 标签列
--------------------

数据表中可能包含：

- phase
- event
- is_jammed
- dir_label
- severity
- episode_id
- frame_id

可选：
- target_mu
- target_sigma
- demo_step（若后续系统另行提供）

请让代码兼容“有些标签不存在”的情况。
在当前阶段，不要把 demo_step 或真实机械臂恢复轨迹作为默认必需输入。

====================
六、模型设计要求
====================

--------------------
1. 状态分类器
--------------------

要求：
- 优先使用轻量模型
- 推荐兼容：
  - RandomForestClassifier
  - GradientBoostingClassifier
  - HistGradientBoostingClassifier
  - 如果环境支持 xgboost/lightgbm，可做可选兼容
- 但必须保证 sklearn 版本可以直接运行

请实现：
- phase 单任务分类
- event 单任务分类
- 或者统一封装成多任务训练器

需要输出：
- classification report
- confusion matrix
- macro / weighted F1
- 按类别 precision / recall
- 特征重要性（如果模型支持）

评估边界请保持清晰：
- 任务二主要输出离线感知与决策指标
- 不要把 overall task success rate、recovery success rate、avg retry count 当作任务二必须产出的主指标
- 这些更适合任务三或系统联调阶段

--------------------
2. 方向模型
--------------------

要求：
- 仅在 jammed 样本上训练
- 第一版做离散方向分类
- 方向类别默认为 4 类
- 预留 8 类配置接口

可选模型：
- RandomForestClassifier
- GradientBoostingClassifier
- LogisticRegression
- LinearSVC（如便于解释）
- 可带 class_weight

需要输出：
- direction classification report
- confusion matrix
- per-class accuracy

--------------------
3. 步长模块
--------------------

请实现两个版本。

版本 A：规则版
- 不依赖真实步长标签
- 根据以下量生成：
  - mu_r
  - sigma_r
  - r_max
- 逻辑要求：
  - 严重度越大，mu_r 越大
  - 一致性越低，sigma_r 越大
  - L 越大，步长越保守
  - r 或 clearance 约束 r_max
- 最终从截断正态分布采样步长

版本 B：半学习版
- 如果数据中存在 target_mu，则训练轻量回归器预测 mu_r
- 若后续系统额外提供 demo_step，也可兼容使用
- sigma_r 可以继续由规则给，也可选支持回归
- 若没有可用步长标签，自动退回规则版
- 仍必须进行截断：
  0 <= step <= r_max

请注意：
- 当前阶段不要默认依赖 demo_step
- 步长学习标签应被视为可选增强，而不是基础前提

请注意：
- 第一步不要学习完整二维补偿向量
- 步长模块只负责幅值或分布参数，不负责方向

====================
七、几何与控制约束
====================

请在代码中显式考虑以下几何先验：

1. L：螺丝伸出长度
2. r：螺丝半径
3. 若用户提供 clearance 或 hole_diameter / screw_diameter，则可进一步计算：
   clearance = (hole_diameter - screw_diameter) / 2

请在步长模块中支持：
- 从 clearance 直接得到 r_max
- 如果没有 clearance，则允许从配置文件读取 r_max 或通过 r 的比例估计

请在代码注释中说明：
- 步长模块只是形成 canonical pose 下的恢复幅值建议
- 真实控制执行不在本工程中完成

====================
八、数据划分要求（非常重要）
====================

必须避免数据泄漏。

请严格做到：
1. 按 episode_id 做 train / val / test 划分
2. 同一 episode 绝不能同时出现在训练集和测试集中
3. 支持：
   - 固定比例划分
   - 按用户给定 episode 列表划分
4. 若样本类别不平衡，要支持：
   - class_weight
   - 随机过采样（若你实现）
   - 或分层采样（在 episode 级受限时给出合理处理）

====================
九、特征处理要求
====================

请实现完整的训练前处理流程，包括：

1. 缺失值处理
2. 数值特征标准化（如有必要）
3. 类别标签编码
4. Pipeline 封装
5. 可选特征子集选择
6. 保存训练时使用的 feature list 和 label encoder

要求：
- 不要把预处理写死在脚本里
- 尽量封装为可复用模块

====================
十、推理接口要求
====================

请实现一个 inference 模块，用于单帧或窗口级推理。

给定一帧或一个小窗口的 canonical pose 特征后，推理流程必须是：

1. 先调用状态分类器
2. 输出：
   - predicted_phase
   - predicted_event
3. 如果 phase != jammed：
   - 不生成恢复向量
   - 输出 none / zero action
4. 如果 phase == jammed：
   - 调用方向模型，得到方向类别
   - 调用步长模块，得到：
     - mu_r
     - sigma_r
     - sampled_step
     - r_max
   - 将方向类别转换为 canonical pose 下的单位向量 u
   - 输出：
     delta_canon = sampled_step * u

请预留一个函数接口，例如：
- map_delta_to_deploy_frame(delta_canon, pose_hint=None, ...)
用于将 canonical pose 下的动作映射回部署系

注意：
- pose_hint 可以是 phi，也可以是其他上游提供的近似姿态信息
- 不要让推理主流程依赖必须存在精确 phi
- 这里只需预留接口和注释
- 不需要依赖真实机械臂 SDK

====================
十一、模型保存与结果输出
====================

请实现模型保存和评估输出。

至少保存：
- classifier model
- direction model
- step model config / regressor
- label encoders
- feature config
- metrics json
- confusion matrix 图片（若你愿意）
- inference demo 脚本

建议输出目录：
outputs/
  classifier/
  direction/
  step_model/
  reports/
  configs/

====================
十二、项目文件要求
====================

请至少输出这些文件，每个都要完整代码：

- config.py
- dataset.py
- features.py
- models.py
- train_classifier.py
- train_direction.py
- step_model.py
- inference.py
- metrics.py
- utils.py
- README.md

如有必要，你可以再增加：
- encoders.py
- pipelines.py
- splitters.py
- constants.py

====================
十三、实现要求
====================

1. 必须使用 Python
2. 优先 sklearn 生态
3. 代码必须完整、可运行
4. 每个文件都要有必要注释
5. 代码中要把特征列表、标签列表、模型类型做成配置项
6. 不要只讲思路，我要完整工程代码
7. 输出代码前，请先简要说明你采用的整体训练策略
8. 然后按文件逐个输出完整代码
9. 最后给 README 风格的运行说明
10. 不要改成端到端动作回归
11. 不要第一版直接回归完整二维补偿向量
12. 必须严格围绕“状态分类 + 方向学习 + 规则/半学习步长”的方案写代码

====================
十四、我希望你采用的整体方法学
====================

请在代码实现中体现以下思想：

1. 原始多源触觉量已经在上游被转换到 canonical pose
2. 分类器主要负责阶段判断和事件判断
3. jammed 后由方向模型预测恢复方向
4. 步长由规则/半学习模块给出
5. 最终恢复向量在 canonical pose 中形成
6. 再预留映射回部署坐标系的接口
7. 整体属于“数据驱动感知 + 模型驱动控制”，而不是端到端黑箱控制

请严格按照以上要求生成完整代码。