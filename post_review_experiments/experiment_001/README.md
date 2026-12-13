# Experiment 001：Gray–Scott

采用两阶段实验设计。

**阶段 A：参数空间探索**
- 四维参数空间中选取 15 组候选参数，加原始参数组，共 16 组。
- 每组使用相同的初始条件生成机制，观察最终动力学状态。
- 统计均匀稳态、结构化图案、组内图案差异、未达到稳态及数值异常；不淘汰 uniform 结果。
- 调用仓库根目录 `pattern_gen_outside_training.py` 的 Task 1 生成并保存 targets，再读取结果分析。

运行：`python run_stage_a_screening.py`

**阶段 B：Inverse optimization**
- 从阶段 A 选择代表性参数组。
- 每组生成 512 个 targets，使用 100 组 initial parameter values。
- 各组采用相同训练配置，记录优化轨迹及异常。
