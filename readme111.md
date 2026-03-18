  这份代码实现的是“任务二”的完整第一版工程：先把触觉观测变成
  离线表格特征，再训练任务二模型，最后做单帧推理。

  任务二不是直接输出机械臂动作，而是输出：

  - phase：当前接触阶段
  - event：是否发生入孔/卡死等事件
  - dir_label：如果 jammed，恢复方向
  - mu_r / sigma_r / sampled_step：恢复步长建议
  - delta_canon：canonical 坐标系下的恢复向量

  先理解项目分两层

  1. 上游数据工程
     位置在 srtp/task2_dataset/collect_episode.py、srtp/
     task2_dataset/vitai_device.py、srtp/task2_dataset/
     transforms.py、srtp/task2_dataset/feature_extractor.py、
     srtp/task2_dataset/fit_calibration.py、srtp/
     task2_dataset/labeling.py、srtp/task2_dataset/
     build_dataset.py。
  2. 下游训练工程
     位置在 srtp/task2_dataset/train_classifier.py、srtp/
     task2_dataset/train_direction.py、srtp/task2_dataset/
     step_model.py、srtp/task2_dataset/inference.py。

  如果你完全不懂任务二，可以把它理解成：

  - 上游负责“造数据”
  - 下游负责“用数据训练模型并推理”

  代码目录里每个核心文件是干什么的

  - srtp/task2_dataset/config.py：所有配置入口。上游采集配置
    和下游训练配置都在这里。
  - srtp/task2_dataset/vitai_device.py：和 ViTai SDK 打交道，
    读 depth、marker、force、slip。
  - srtp/task2_dataset/collect_episode.py：在线采集一个
    episode 到本地目录。
  - srtp/task2_dataset/transforms.py：marker 规范化、raw 特征
    计算、2x2 标定、canonical 对齐。
  - srtp/task2_dataset/feature_extractor.py：从单个 raw
    episode 提取 frame-level 特征。
  - srtp/task2_dataset/weak_label_rules.py：规则弱标签。
  - srtp/task2_dataset/labeling.py：人工标签和弱标签合并。
  - srtp/task2_dataset/fit_calibration.py：拟合 mu0 /
    sigma0 / W / b。
  - srtp/task2_dataset/build_dataset.py：从 raw 批量构建
    processed 和 merged features/labels。
  - srtp/task2_dataset/train_classifier.py：训练 phase 和
    event 分类器。
  - srtp/task2_dataset/train_direction.py：训练 jammed-only
    方向分类器。
  - srtp/task2_dataset/step_model.py：规则版/半学习版步长模
    块。
  - srtp/task2_dataset/inference.py：单帧推理入口。
  - srtp/task2_dataset/tests_smoke.py：最小烟测。

  你应该按什么顺序用

  1. 准备环境
  2. 采集 raw episode 或准备已有 raw 数据
  3. 拟合 calibration
  4. 构建 merged features/labels
  5. 训练 phase/event
  6. 训练 direction
  7. 训练 step model
  8. 用 inference 做单帧推理

  第一步：环境
  在项目目录：

  cd /home/liufeng/srtp/task2_dataset
  python3 -m py_compile *.py

  如果要真实采集，还需要 ViTai SDK 可导入。srtp/
  task2_dataset/vitai_device.py 会优先直接 import
  pyvitaisdk，失败时再看环境变量。

  第二步：采集 raw episode
  最小命令：

  python3 collect_episode.py \
    --output /path/to/dataset_root/raw/episode_0001 \
    --episode-id episode_0001 \
    --L 18.0 \
    --r 4.0

  采集时：

  - r：开始/停止录制
  - s：保存 metadata
  - q：退出

  产物目录大概会像这样：

  episode_0001/
    metadata.json
    timestamps.csv
    depth/
    marker_dx/
    marker_dy/
    marker_origin/
    marker_current/
    marker_offset/
    force6d.csv
    slip.csv

  第三步：标定 calibration
  如果你有专门标定数据目录：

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

  运行：

  python3 fit_calibration.py \
    --input /path/to/dataset_root/calib \
    --output /path/to/dataset_root/outputs/calib_params.json

  输出的 srtp/task2_dataset/calib_params.json 会被下游构建和
  训练用到。

  第四步：构建离线数据表

  python3 build_dataset.py \
    --input /path/to/dataset_root/raw \
    --output /path/to/dataset_root/processed \
    --calib /path/to/dataset_root/outputs/calib_params.json

  它会生成两类结果：

  - processed/episode_xxxx/：每个 episode 的 features/labels
  - outputs/merged_features.* 和 outputs/merged_labels.*：总
    表

  这一步之后，你就拿到了任务二训练真正要吃的数据。

  第五步：理解 merged_features 里最关键的列
  你最需要关心的是这些：

  - delta_x
  - m_y_canon
  - m_z_canon
  - abs_m_y_canon
  - abs_m_z_canon
  - delta_abs_m_y
  - delta_abs_m_z
  - delta_delta_x
  - CoP_x
  - CoP_y
  - L
  - r
  - episode_id
  - frame_id

  labels 侧最关键的是：

  - phase
  - event
  - dir_label
  - severity

  第六步：训练状态分类器

  python3 train_classifier.py \
    --data /path/to/training_table.csv \
    --output /path/to/outputs

  这会训练两个模型：

  - phase
  - event

  输出在：

  - srtp/task2_dataset/classifier
  - phase_artifact.joblib
  - event_artifact.joblib
  - metrics json
  - confusion matrix csv

  第七步：训练方向模型
  前提是数据里有 jammed 且这些样本里至少一部分有 dir_label。

  python3 train_direction.py \
    --data /path/to/training_table.csv \
    --output /path/to/outputs

  输出在 direction/。

  第八步：训练步长模块

  python3 step_model.py \
    --data /path/to/training_table.csv \
    --output /path/to/outputs

  逻辑是：

  - 如果表里有 target_mu 或 demo_step，会做半学习版
  - 否则退回规则版

  输出在 step_model/。

  第九步：做推理
  先准备一条单帧 json，比如：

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

  运行：

  python3 inference.py \
    --outputs /path/to/outputs \
    --input-json /path/to/sample_frame.json

  推理流程是：

  1. 先判 phase
  2. 再判 event
  3. 如果 phase != jammed，返回 zero action
  4. 如果 phase == jammed，继续预测 dir_label
  5. 再由步长模块给出 mu_r / sigma_r / sampled_step
  6. 最终形成 delta_canon

  如果你完全不想碰真实传感器，怎么快速理解代码
  直接跑：

  cd /home/liufeng/srtp/task2_dataset
  python3 tests_smoke.py
  python3 debug_transform_demo.py

  这两个脚本适合第一次熟悉项目：

  - srtp/task2_dataset/tests_smoke.py 看最小链路是否通
  - srtp/task2_dataset/debug_transform_demo.py 看 transform
    后的关键值

  几个你必须知道的设计边界

  - 任务二不是端到端动作回归
  - delta_x 是轴向接触主特征
  - m_z_raw 来自 marker 位移场
  - m_y_raw 是深度代理特征，不是严格物理真值
  - D_max 和 Area 不是默认核心特征
  - 推理输出的是 canonical 恢复建议，不是直接控制指令

  初学者最容易踩的坑

  - 没有 dir_label 时，train_direction.py 会没法训练
  - 没有 jammed 样本时，step_model.py 没法训练
  - calibration 数据太少时，fit_calibration.py 会退化并发
    warning
  - 训练和推理都默认输入的是“已经在 canonical 语义空间下”的表
    格，不要把 raw 图片直接喂给训练脚本

  推荐你第一次真正使用时这样做

  1. 先跑 srtp/task2_dataset/tests_smoke.py
  2. 准备一个很小的 raw 数据集，1 到 3 个 episode
  3. 跑一次 build_dataset.py
  4. 先检查 merged table 列名和数值是否合理
  5. 再训练 classifier

最小 Demo 手册

  下面这份是按“第一次上手、目标是尽快跑通”写的。

  0. 先确认你在对的目录

  cd /home/liufeng/srtp/task2_dataset

  1. 先做健康检查

  python3 -m py_compile *.py
  python3 tests_smoke.py
  python3 debug_transform_demo.py

  如果这三步都正常，说明：

  - 代码语法没问题
  - 最小离线链路没坏
  - transform 链能跑

  2. 你先决定自己现在是哪种情况
  有两种常见起点：

  1. 你已经有 raw episode 数据
     直接从“标定/构建数据集”开始。
  2. 你还没有数据，想先采一段
     先走“采集 episode”。

  ———

  ## A. 如果你要先采数据

  3. 准备一个输出目录
  例如：

  mkdir -p /home/liufeng/task2_demo/raw

  4. 采一个 episode

  python3 collect_episode.py \
    --output /home/liufeng/task2_demo/raw/episode_0001 \
    --episode-id episode_0001 \
    --L 18.0 \
    --r 4.0 \
    --notes "first demo episode"

  运行后用键盘控制：

  - r：开始/停止录制
  - s：保存 metadata
  - q：退出

  5. 采完后检查目录

  find /home/liufeng/task2_demo/raw/episode_0001 -maxdepth 2
  | sort

  你至少应该看到：

  - metadata.json
  - depth/ 或 marker 相关目录
  - marker_dx/ / marker_dy/ 或 marker_offset/

  如果这些都没有，说明采集没真正录到帧。

  ———

  ## B. 如果你已经有 raw 数据

  假设你的目录是：

  /home/liufeng/task2_demo/raw/
    episode_0001/
    episode_0002/

  那就直接继续下面步骤。

  ———

  ## C. 标定 calibration

  6. 准备 calibration 数据目录
  最理想是：

  /home/liufeng/task2_demo/calib/
    free_space/
    pure_y_pos/
    pure_y_neg/
    pure_z_pos/
    pure_z_neg/
    mix_ypos_zpos/
    mix_ypos_zneg/
    mix_yneg_zpos/
    mix_yneg_zneg/

  如果现在没有完整标定数据，也可以先跳过这一步，用 calib=None
  跑最小流程，但正式训练前建议补上。

  7. 拟合 calibration

  mkdir -p /home/liufeng/task2_demo/outputs
  python3 fit_calibration.py \
    --input /home/liufeng/task2_demo/calib \
    --output /home/liufeng/task2_demo/outputs/
  calib_params.json

  8. 检查标定结果

  cat /home/liufeng/task2_demo/outputs/calib_params.json

  你应该能看到：

  - mu0
  - sigma0
  - W
  - b

  ———

  ## D. 构建离线数据集

  9. 从 raw 构建 processed 和 merged

  python3 build_dataset.py \
    --input /home/liufeng/task2_demo/raw \
    --output /home/liufeng/task2_demo/processed \
    --calib /home/liufeng/task2_demo/outputs/
  calib_params.json

  如果你没有 calibration，也可以先试：

  python3 build_dataset.py \
    --input /home/liufeng/task2_demo/raw \
    --output /home/liufeng/task2_demo/processed

  10. 看输出目录

  find /home/liufeng/task2_demo -maxdepth 3 | sort

  你应该看到：

  - processed/episode_xxxx/features.*
  - processed/episode_xxxx/labels.*
  - outputs/merged_features.*
  - outputs/merged_labels.*

  ———

  ## E. 确认训练表是否可用

  11. 找到 merged features 文件
  可能是：

  - merged_features.parquet
  - 或 merged_features.pkl
  - 或 merged_features.csv

  同理 labels 也是一样。

  12. 用 pandas 快速看列
  如果是 csv：

  python3 - <<'PY'
  import pandas as pd
  df = pd.read_csv('/home/liufeng/task2_demo/outputs/
  merged_features.csv')
  print(df.columns.tolist())
  print(df.head())
  PY

  你重点看这些列是否存在：

  - delta_x
  - m_y_canon
  - m_z_canon
  - episode_id
  - frame_id

  label 侧重点看：

  - phase
  - event
  - dir_label
  - severity

  ———

  ## F. 训练 phase / event

  13. 训练状态分类器
  如果你的训练表是 csv：

  python3 train_classifier.py \
    --data /home/liufeng/task2_demo/outputs/
  merged_features.csv \
    --output /home/liufeng/task2_demo/model_outputs

  如果实际训练用的是 features+labels 合并表，就把你真实表路径
  传进去。当前训练脚本默认是一张 frame-level 表，里面同时有特
  征列和标签列。

  14. 检查 classifier 输出

  find /home/liufeng/task2_demo/model_outputs/classifier
  -maxdepth 1 | sort

  你应该看到：

  - phase_artifact.joblib
  - event_artifact.joblib
  - phase_summary.json
  - event_summary.json

  ———

  ## G. 训练方向模型

  15. 先确认有 jammed + dir_label

  python3 - <<'PY'
  import pandas as pd
  df = pd.read_csv('/home/liufeng/task2_demo/outputs/
  merged_features.csv')
  if 'phase' in df.columns:
      print(df['phase'].value_counts(dropna=False))
  if 'dir_label' in df.columns:
      print(df['dir_label'].value_counts(dropna=False))
  PY

  如果没有 jammed 或没有 dir_label，方向模型训练不了。

  16. 训练方向模型

  python3 train_direction.py \
    --data /home/liufeng/task2_demo/outputs/
  merged_features.csv \
    --output /home/liufeng/task2_demo/model_outputs

  17. 检查输出

  find /home/liufeng/task2_demo/model_outputs/direction
  -maxdepth 1 | sort

  ———

  ## H. 训练步长模块

  18. 训练步长模块

  python3 step_model.py \
    --data /home/liufeng/task2_demo/outputs/
  merged_features.csv \
    --output /home/liufeng/task2_demo/model_outputs

  如果表里有：

  - target_mu
  - 或 demo_step

  它会走半学习版；否则走规则版。

  19. 检查输出

  find /home/liufeng/task2_demo/model_outputs/step_model
  -maxdepth 1 | sort

  你应该看到：

  - step_model.joblib
  - step_model_config.json

  ———

  ## I. 单帧推理

  20. 准备一个测试 json

  cat > /home/liufeng/task2_demo/sample_frame.json <<'JSON'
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
  JSON

  21. 跑推理

  python3 inference.py \
    --outputs /home/liufeng/task2_demo/model_outputs \
    --input-json /home/liufeng/task2_demo/sample_frame.json

  你会得到类似结果：

  - predicted_phase
  - predicted_event
  - predicted_direction
  - mu_r
  - sigma_r
  - sampled_step
  - delta_canon
  - delta_deploy

  ———

  ## J. 如果你只想验证“训练链能不能跑”

  可以先自己造一张很小的 csv，再跑训练脚本。
  这是最省时间的排错法，因为不依赖真实传感器。

  ———

  ## K. 第一次上手最推荐的顺序

  cd /home/liufeng/srtp/task2_dataset
  python3 tests_smoke.py
  python3 debug_transform_demo.py

  然后：

  1. 准备 raw/
  2. 跑 fit_calibration.py
  3. 跑 build_dataset.py
  4. 检查 merged 表
  5. 跑 train_classifier.py
  6. 跑 train_direction.py
  7. 跑 step_model.py
  8. 跑 inference.py

  ———

  ## L. 常见报错怎么理解

  1. No jammed samples were found
  说明你的数据里没有 phase=jammed，或者弱标签没有成功生成
  jammed。

  2. No jammed samples with dir_label were found
  说明方向模型训练数据不够，至少部分 jammed 样本需要
  dir_label。

  3. Calibration requires free_space samples
  说明 calibration 目录缺 free_space/ 或里面没有有效
  episode。

  4. Cannot parse frame index from stem
  说明你的帧文件名太奇怪，建议统一成 000001.npy 这种风格。

  5. 推理输出全是 zero action
  通常是 predicted_phase != jammed，这不是 bug，说明模型认为
  当前不需要恢复。

  ———

  ## M. 你现在最该记住的一件事

  任务二这套代码的主线是：

  raw episode
  -> 特征提取与标定
  -> frame-level 表格
  -> phase/event 分类
  -> jammed 时方向分类
  -> 步长模块
  -> delta_canon

  不是：

  传感器输入 -> 直接输出机械臂动作

• 真实数据准备规范

  这份是给“准备把真实数据喂进这套代码”的人看的。重点不是模
  型，而是你要把数据组织对，否则后面构建、训练、推理都会很痛
  苦。

  ———

  ## 1. 先记住最重要的原则

  任务二的数据单位是 episode，不是单帧。

  也就是说，你不要先把所有帧打散成一堆无来源图片；你应该先保
  留：

  - 这个 episode 是哪一次插孔过程
  - 这一段过程的 metadata 是什么
  - 每一帧在这个 episode 里的顺序是什么

  因为后面这些都依赖 episode：

  - 动态特征
  - 事件对齐
  - 弱标签
  - 训练/验证/测试划分

  ———

  ## 2. raw 数据目录应该长什么样

  推荐你按这个目录组织：

  dataset_root/
    raw/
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
      episode_0002/
        ...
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
    processed/
    outputs/

  不是每个子目录都必须有，但：

  - metadata.json 建议必须有
  - depth/ 或 marker 相关目录至少要有一类
  - marker 推荐尽量保存 marker_origin / marker_current /
    marker_offset
  - 如果没有 marker_offset，至少保存 marker_dx / marker_dy

  ———

  ## 3. 单个 episode 里必须尽量保证什么

  ### 必需

  - metadata.json
  - 至少一类可提特征的数据：
      - depth/
      - marker_offset/
      - 或 marker_dx/ + marker_dy/

  ### 强烈建议

  - depth/
  - marker_origin/
  - marker_offset/

  ### 可选

  - force6d.csv
  - slip.csv
  - warped/
  - raw_img/
  - xyz/

  ———

  ## 4. 帧文件名规范

  最推荐统一用纯数字、固定宽度：

  000001.npy
  000002.npy
  000003.npy

  对应地：

  - depth/000001.npy
  - marker_offset/000001.npy
  - marker_origin/000001.npy

  虽然现在代码已经能容忍 frame_0001.npy 这类名字，但你不要依
  赖这个容错。
  最稳的还是纯数字 stem。

  ———

  ## 5. metadata.json 应该怎么写

  最小建议格式：

  {
    "episode": {
      "episode_id": "episode_0001",
      "L": 18.0,
      "r": 4.0,
      "theta": null,
      "phi": null,
      "notes": "manual insertion demo",
      "label_hints": {},
      "object_name": "screw",
      "operator": "liufeng"
    }
  }

  ### 这些字段的意义

  - episode_id
    训练和划分时的重要 ID。建议和目录名一致。
  - L
    螺丝伸出长度。
  - r
    螺丝半径。
  - theta
    可选粗略面内角提示，不是必须。
  - phi
    可选粗略滚转提示，不是必须。
  - notes
    人工备注。
  - label_hints
    如果你后面想加一些手工提示，可以放这里。

  ### 强建议

  - episode_id 不要缺
  - L 和 r 尽量填
  - theta、phi 不确定就填 null，不要乱写 0.0

  ———

  ## 6. depth 数据怎么准备

  目录：

  episode_0001/depth/

  每帧一个 .npy，例如：

  000001.npy
  000002.npy

  内容要求：

  - 2D 数组
  - 数值型
  - 表示沿 z 方向压入深度

  代码会用它来算：

  - CoP_x
  - CoP_y
  - delta_D_x
  - m_y_raw

  如果没有 depth：

  - 主流程仍然能部分工作
  - delta_x、m_z_raw 仍可从 marker 算
  - 但 m_y_raw 会退化

  ———

  ## 7. marker 数据怎么准备

  项目现在兼容两种常见形式：

  ### 形式 A：flat

  (N, 2)

  ### 形式 B：grid

  (H, W, 2)

  这两种都可以。

  ### 最推荐保存

  - marker_origin/
  - marker_current/
  - marker_offset/

  ### 如果做不到，至少保存

  - marker_dx/
  - marker_dy/

  因为代码支持 fallback：

  - 如果没有 marker_offset.npy
  - 会尝试从 marker_dx + marker_dy 组装

  ### 重要约定

  当前代码默认 flat marker 点坐标语义是：

  - [x, y]
  - 也就是 [column, row]

  不要自己混成 [row, col] 再不说明。

  ———

  ## 8. marker_origin / current / offset 的意义

  - marker_origin
    接触前或参考状态下的 marker 坐标
  - marker_current
    当前帧 marker 坐标
  - marker_offset
    current - origin

  这三者中：

  - delta_x 主要来自 offset[:, 0]
  - m_z_raw 来自 origin + offset 的组合关系
  - 没有 origin 时，m_z_raw 还能退化算，但会更弱

  所以如果你真要做正式数据集，建议尽量保留 origin。

  ———

  ## 9. force6d / slip 应该怎么准备

  ### force6d.csv

  如果 SDK 能给，就保存。建议格式：

  frame_index,force_dim,value_0,value_1,value_2,value_3,value
  _4,value_5
  1,6,...
  2,6,...

  ### slip.csv

  建议格式：

  frame_index,slip_state
  1,none
  2,slip_left

  这两个不是主依赖，但保留有利于后续分析。

  ———

  ## 10. calibration 数据应该怎么采

  标定不是普通 episode，它是“专门给 2x2 标定层监督”的数据。

  推荐目录：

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

  每个组下面可以有多个 episode：

  calib/free_space/episode_0001
  calib/free_space/episode_0002

  ### 各组大概含义

  - free_space
    无接触、自由空间样本，用来估计零偏
  - pure_y_pos / pure_y_neg
    主要激发 y 方向语义
  - pure_z_pos / pure_z_neg
    主要激发 z 方向语义
  - mix_*
    混合方向样本

  ### 如果 calibration 不完整会怎样

  - 代码还能跑
  - 但会 warning
  - 标定层可能退化成 identity，效果会差

  所以正式实验不要偷懒，至少保证：

  - free_space 有数据
  - 另外至少两个方向组有数据

  ———

  ## 11. manual labels 应该怎么准备

  srtp/task2_dataset/labeling.py 支持从 episode 目录里读：

  - labels.json
  - labels.csv
  - notes.json

  建议你统一用：

  - labels.json 做段级标注
  - 或 labels.csv 做逐帧标注

  ———

  ## 12. 如果做逐帧标签

  最简单的 csv：

  frame_index,phase,event,dir_label,severity
  1,free,none,,
  2,surface_contact,none,,
  3,jammed,jam_onset,+y,medium
  4,jammed,none,+y,medium

  这种最直接，不需要自动事件对齐。

  ———

  ## 13. 如果做区间标签

  更推荐用于人工标注。
  例如 labels.json：

  {
    "segments": [
      {
        "frame_start": 1,
        "frame_end": 20,
        "phase": "free",
        "event": "none"
      },
      {
        "frame_start": 21,
        "frame_end": 45,
        "phase": "surface_contact",
        "event": "none"
      },
      {
        "frame_start": 46,
        "frame_end": 55,
        "phase": "inserting",
        "event": "hole_entry"
      },
      {
        "frame_start": 56,
        "frame_end": 70,
        "phase": "jammed",
        "event": "jam_onset",
        "dir_label": "+y",
        "severity": "medium"
      }
    ]
  }

  代码会做两件事：

  - 先把区间展开成帧
  - 对 hole_entry / jam_onset / jam_release 这种事件，在区间
    内自动对齐到更具体的 frame

  ———

  ## 14. phase / event / dir_label / severity 应该怎么理解

  ### phase

  只能是：

  - free
  - surface_contact
  - inserting
  - jammed

  ### event

  只能是：

  - none
  - hole_entry
  - jam_onset
  - jam_release

  ### dir_label

  第一版最推荐：

  - +y
  - -y
  - +z
  - -z

  也兼容 8 类扩展：

  - +y+z
  - +y-z
  - -y+z
  - -y-z

  ### severity

  建议：

  - low
  - medium
  - high

  ———

  ## 15. dir_label 什么时候必须有

  不是所有帧都要有。

  建议：

  - 只有 phase == jammed 的帧才考虑 dir_label
  - 非 jammed 的帧可以留空

  这和代码逻辑是一致的，因为方向模型只在 jammed 样本上训练。

  ———

  ## 16. 你最容易犯的数据组织错误

  ### 错误 1：episode_id 和目录名乱套

  建议：

  - metadata.json 里的 episode_id
  - 和目录名 episode_0001
    保持一致

  ### 错误 2：帧号不连续或跨目录不统一

  建议：

  - 单个 episode 内从 000001 连续编号
  - 不要一个目录里混 1.npy、0002.npy、frame_3.npy

  ### 错误 3：marker_dx 和 marker_dy 形状不一样

  这会直接导致 fallback 失败。

  ### 错误 4：把 theta / phi 随手写成 0

  如果你根本没测，就写 null，不要伪造精确值。

  ### 错误 5：训练表只留 features，不留 labels

  训练 classifier / direction 时，你必须保证同一张表里有对应
  标签列，或者你自己先把 features 和 labels merge 好。

  ———

  ## 17. 推荐的数据准备顺序

  第一次准备真实数据，建议按这个顺序：

  1. 先采 2 到 3 个普通 episode
  2. 检查 raw 目录结构
  3. 再采 calibration 数据
  4. 先跑 build_dataset.py
  5. 看 merged features/labels 是否合理
  6. 再扩大采集规模
  7. 最后再正式训练

  不要一开始就疯狂采几百段，然后才发现目录结构错了。

  ———

  ## 18. 构建后你应该人工检查什么

  先看表头：

  - 是否有 delta_x
  - 是否有 m_y_canon
  - 是否有 m_z_canon
  - 是否有 phase
  - 是否有 event

  再看数值：

  - delta_x 是否基本有变化
  - m_y_canon / m_z_canon 是否不是全零
  - phase 是否不是全都一样
  - dir_label 是否只在 jammed 段出现

  ———

  ## 19. 我建议你给数据集加一份人工总表

  比如：

  dataset_root/episode_manifest.csv

  内容可以包括：

  - episode_id
  - operator
  - object_name
  - L
  - r
  - has_depth
  - has_marker_offset
  - has_manual_labels
  - quality_flag
  - notes

  这不是代码强制要求，但对真实项目很有帮助。

  ———

  ## 20. 一句话总结真实数据应该怎么准备

  最稳的做法是：

  按 episode 组织
  + 保留 metadata
  + 尽量保存 depth 和 marker_origin/current/offset
  + calibration 单独采
  + labels 用统一 phase/event/dir_label/severity 体系
  + 在 build_dataset 前先人工抽查目录和帧名