"""Calibration, controller and MDG experiment readouts for the English UI."""

from .control_english import EXACT as _CONTROLS


EXACT: dict[str, str] = {
    # Calibration
    "A(q)X=YB：A 为基座到法兰，X 为法兰到 STS 固定参考系，Y 为基座到跟踪仪测量系。"
    "STS 采用两轴零位的光学参考，仿真测量视为已完成主动靶标两轴补偿。":
        "A(q)X = YB\n\nA maps the base to the flange, X the flange to the fixed STS frame, "
        "and Y the base to the tracker frame.\n\nThe STS optical reference uses zero angles on both axes. "
        "Simulated measurements include compensation for both axes.",
    "候选池在当前关节角附近按限位采样，未做碰撞或遮挡筛选。AX=YB 初始化使用全部候选测量；"
    "优选数是后续拟合预算。独立验证集不参与初始化、选姿或求解。标定结果不覆盖物理真值或原始 URDF。":
        "Candidate poses are sampled near the current joint angles within joint limits. "
        "Collision and line-of-sight checks are skipped.\n\nAll candidates initialize AX = YB. "
        "Only selected poses enter the fit. Validation poses are held out throughout.\n\n"
        "Calibration preserves the ground truth and the original URDF.",
    "X/Y 偏差右乘在名义变换后，仅作用于合成标定测量，单位 mm / 固定轴 XYZ °。不会移动 STS 网格。"
    "SE(3) 左乘噪声沿用论文：旋转噪声会耦合观测点位置；选择独立噪声可直接指定光学中心坐标噪声。":
        "X and Y offsets postmultiply the nominal transforms for synthetic measurements. "
        "Use mm and fixed-axis XYZ angles in degrees. The STS mesh stays fixed.\n\n"
        "With left-multiplicative SE(3) noise, rotation also perturbs the measured position. "
        "Use independent noise to specify optical center position noise directly.",
    "已读取历史标定结果，对应当时的场景快照。": "Saved results refer to the scene at calibration time.",
    "生成测量数据后运行标定，结果将在这里显示。": "Generate measurements and run calibration to see results.",
    "方法 / 优选": "Method / selection",
    "位置 RMS / mm": "Position RMS (mm)",
    "姿态 RMS / °": "Rotation RMS (°)",
    "已完成": "Complete",
    "已停止": "Stopped",
    "失败": "Failed",
    "当前结果参数": "Estimated parameters",
    "固定名义 M：X 为等效手眼参数，可能吸收末端几何误差。":
        "With nominal M fixed, the effective hand–eye transform X may absorb end-effector geometry errors.",
    "当前数据秩不足，参数不可唯一辨识；请增加关节激励或调整采样范围。":
        "Rank deficiency prevents unique identification. Increase joint excitation or adjust the sampling range.",
    "轴": "Axis",
    "轴线上最近点 / mm": "Nearest point (mm)",
    "单位方向": "Unit vector",
    "MDH 参数列：α / rad、a / mm、θ / rad、d / mm、扩展参数":
        "MDH columns · α (rad), a (mm), θ (rad), d (mm), extra parameters",
    "正在启动 MATLAB，执行原始标定 / 优选算法。": "Starting MATLAB for calibration and pose selection…",
    "请先停止当前标定计算": "Stop calibration first.",
    "标定正在计算": "Calibration in progress",
    "进入系统参数标定，请重新规划后执行。": "Calibration mode active. Replan before execution.",
    "标定设置已保存": "Calibration settings saved",
    "标定数据设置已应用": "Calibration data settings applied",
    "标定测量与手眼误差已应用": "Measurement and hand–eye errors applied",
    "请等待或停止标定计算后再预览机器人位姿": "Wait for calibration to finish or stop it before previewing a pose.",
    "请先生成当前场景的标定数据": "Generate calibration data for this scene first.",
    "标定位姿预览": "Pose preview",
    "尚无标定结果": "No calibration results",

    # Controller comparison
    "只规划一次，各方法从同一名义起点开始，分别重置控制器与噪声种子。只统计沿轨迹阶段，不统计关节空间入轨。"
    "测试使用已应用参数；期间修改路径、模型、控制参数或速度将中止本轮对比。"
    "碰撞、遮挡与测量失效继续执行原有暂停逻辑；控制限幅导致失败时记录原因并测试下一方法。"
    "每轮结果自动写入独立目录，逐样本 CSV 不受单次记录 50000 点限制。":
        "All runs share one plan and nominal start pose. Each run resets the controller and noise seed. "
        "Metrics cover path tracking and exclude the initial joint motion.\n\n"
        "Changing the path, model, controller settings or speed ends the comparison. "
        "Collisions, optical occlusion and invalid measurements can pause motion. "
        "If control limits cause a failure, the test logs the reason and continues with the next method.\n\n"
        "Each comparison has its own output folder. The CSV includes every sample, even above 50,000 points.",
    "方法": "Method",
    "状态 / 进度": "Status / progress",
    "位置 RMS": "Position RMS",
    "姿态 RMS": "Rotation RMS",
    "位置峰值": "Peak position error",
    "姿态峰值": "Peak rotation error",
    "限幅次数": "Saturations",
    "位置 RMS 改善": "Position RMS reduction",
    "位置误差 / mm": "Position error (mm)",
    "姿态误差 / °": "Orientation error (°)",
    "尚无完成记录。曲线随各方法执行更新。": "No runs completed. Traces update during each run.",
    "RMS 含起点收敛段；失败/中止仅统计已执行段，不参与完整轨迹改善率比较。":
        "RMS includes initial convergence. Partial runs cover only the executed portion and are excluded "
        "from full-path improvement scores.",
    "开环": "Open loop",
    "● 开环": "● Open loop",
    "全方法测试：正在统一规划参考轨迹…": "Planning a shared reference toolpath…",
    "尚无全方法测试结果": "No comparison results",
    "全方法测试正在运行": "Comparison in progress",
    "请先恢复有效测量": "Restore valid measurements first.",
    "没有有效规划": "No valid plan",
    "导轨已改变，请重新规划": "Rail position changed. Replan the toolpath.",
    "尚不能继续：当前检测到碰撞": "Cannot resume while a collision is detected.",

    # Feedback and geometric errors
    "零位偏差、原点偏移和轴系偏转为固定的几何参数误差；每次运动保持一致。"
    "原点与轴系偏转在名义关节局部坐标系内定义。示例为演示参数，并非该机器人的实测标定值。"
    "只修改实际模型，规划与全部控制器仍使用名义参数；原始 URDF 文件保持不变。":
        "Zero offsets, origin shifts and axis tilts remain fixed across motions. "
        "Shifts and tilts use the nominal joint frame. Example values are for demonstration only.\n\n"
        "Errors affect the simulated plant. Planning and control use nominal parameters. The original URDF is unchanged.",
    "此处为仿真测量闭环，4 ms 是数值积分周期，不表示浏览器或 Python 达到硬实时。"
    "期望位置取自路径；仅位置模式的自由姿态沿用名义规划，法向模式保留规划的自由滚转。"
    "蓝色为期望，红色为实际，灰色为同点开环参考。开环参考误差由相同偏差模型执行未修正关节计算，用于对照；不会输入控制器。":
        "The simulation uses a 4 ms integration step with no hard real-time guarantee. "
        "The toolpath sets the target position. The nominal plan supplies unconstrained orientation or roll.\n\n"
        "Blue shows the target, red the actual pose and gray the open-loop reference. "
        "The reference uses uncorrected joint commands on the same error model and is excluded from feedback.",
    "Lie-SMC 按论文 A3 固定增益消融构造；IK-P 是通用微分逆运动学比例反馈基线，并非文献 [27] 的模糊 PID 复现；"
    "任务空间 PI 依据 Modern Robotics 第 11.3 节，增加积分限幅与关节限幅时冻结积分。"
    "比较时请固定轨迹、速度、偏差、控制周期和噪声。每次开始重置控制器与噪声种子，暂停/继续保留状态。":
        "Lie-SMC uses the fixed-gain variant in A3. IK-P is a differential IK baseline with proportional feedback. "
        "It does not implement the fuzzy PID in [27]. Task-space PI follows Modern Robotics Section 11.3, "
        "with integral bounds and an integrator freeze at joint saturation.\n\n"
        "Keep the path, speed, errors, control period and noise fixed. Starting resets the controller and noise seed. "
        "Pausing preserves both.",
    "已切换闭环控制设置。": "Control settings changed.",
    "实际模型参数已改变，请重新规划。": "Plant parameters changed. Replan the toolpath.",
    "实际参数已更新；名义规划参数保持不变，请重新规划后比较开环与闭环。":
        "Plant updated. The nominal model is unchanged. Replan before comparing controllers.",
    "闭环参数已应用，下次开始执行时生效。": "Controller settings will take effect on the next run.",
    "请先选择开环观测或闭环控制方法": "Select a control mode first.",
    "正在入轨；到达轨迹起点后开始闭环采样。": "Moving to the start point. Feedback sampling begins on arrival.",
    "已启用实际模型偏差 · 同一关节指令": "Plant errors enabled · Identical joint commands",
    "理想参数 · 同一关节指令": "Ideal model · Identical joint commands",
    "红：实际误差　灰：同点开环参考": "Red · Actual error    Gray · Open-loop reference",
    "暂停本轮执行": "Pause run",
    "继续本轮执行": "Resume run",
    "还没有闭环或开环观测记录": "No recorded control samples",
    "闭环记录文件应为 .csv": "Choose a CSV file for the control log.",

    # MDG parameter sweeps
    "工时 (s)": "Time (s)",
    "轮廓法向刚度 (N/mm)": "Normal stiffness (N/mm)",
    "平均载荷刚度 (N/mm)": "Mean load stiffness (N/mm)",
    "站数": "Stations",
    "换站次数": "Changes",
    "正在取消，已完成的实验组可导出。": "Canceling. Completed runs can be exported.",
    "Pareto 前沿": "Pareto front",
    "关闭图表": "Close plot",
    "MDP 实验 · 加工工时与平均轮廓法向刚度的 Pareto 前沿": "Machining time and mean normal stiffness",
    "MDP 实验 · 加工工时与平均载荷刚度的 Pareto 前沿": "Machining time and mean load stiffness",
    "预计加工总工时与平均轮廓法向刚度": "Machining time and mean normal stiffness",
    "预计加工总工时与平均载荷刚度": "Machining time and mean load stiffness",
    "当前没有可绘制的可行方案": "No feasible solutions to plot",
    "预计加工总工时 (s) · 越小越好": "Machining time (s) · Minimize",
    "平均轮廓法向刚度 (N/mm) · 越大越好": "Mean normal stiffness (N/mm) · Maximize",
    "平均载荷刚度 (N/mm) · 越大越好": "Mean load stiffness (N/mm) · Maximize",
    "× 后的数字表示该点重合的实验组数": "× indicates the number of runs sharing a point.",
}


PATTERNS: list[tuple[str, str]] = [
    (r"独立验证点位置误差（上限 ([\d.e+-]+) mm）", "Validation position error (scale to $1 mm)"),
    (r"已生成 (\d+) 个候选和 (\d+) 个独立验证位姿。导轨固定 ([-\d.]+) m。",
     "Generated $1 candidate poses and $2 validation poses. Rail fixed at $3 m."),
    (r"已完成 (\d+) / (\d+)：", "Completed $1/$2 · "),
    (r"标定计算结束：(\d+) 项完成，(\d+) 项失败。可导出报告。",
     "Calibration complete · Succeeded $1 · Failed $2. Report available."),
    (r"预览序号应为 1～(\d+)", "Select a preview index from 1 to $1"),
    (r"全方法测试结束：(\d+)/5 完成。结果：", "Comparison complete · $1/5 successful · "),
    (r"全方法测试 (\d+/5)：", "Comparison $1 · "),
    (r"^完成 ([\d.]+%)$", "Done $1"),
    (r"^失败 ([\d.]+%)$", "Failed $1"),
    (r"^跳过 ([\d.]+%)$", "Skipped $1"),
    (r"^中止 ([\d.]+%)$", "Stopped $1"),
    (r"^未运行 ([\d.]+%)$", "Pending $1"),
    (r"执行 ([\d.]+)%", "Tracking $1%"),
    (r"已选择 (.+?)；开始执行会建立新记录。", "Selected $1. Starting a run creates a new log."),
    (r"；限幅 (\d+) 次", " · Saturations $1"),
    (r"候选站位 (\d+) 个：", "Candidate stations ($1) · "),
    (r"。([KP]) 按切削实际使用的不同站位计数。", ". $1 counts distinct stations used for cutting."),
    (r"进给 ([\d.]+) mm/s · 导轨 ([\d.]+) mm/s。", "Feed $1 mm/s · Rail $2 mm/s."),
    (r"冗余角范围 ([-\d.]+)° → ([-\d.]+)°", "Roll range $1° → $2°"),
    (r"固定冗余角 ([-\d.]+)°", "Fixed roll $1°"),
    (r"角度数 ([\d,]+)", "Angle count $1"),
    (r"冗余角(?:步长)? ([\d.]+)° · 采样 ([\d.]+) mm", "Angle step $1° · Sample spacing $2 mm"),
    (r"冗余角(?:步长)? ([\d.]+)° · 全刀位 · 轮廓法向刚度 · 换站抬落刀 ([\d.]+) s。",
     "Angle step $1° · Full CL sequence · Normal stiffness · Lift/lower $2 s."),
    (r"当前为 (\w+)，可填 sparse、dense、compare", "Current value $1. Choose sparse, dense or compare"),
    (r"正在测试 (.+?) · 共 (\d+) 组。", "Testing $1 · Runs $2."),
    (r"完成 (\d+/\d+) 组，其中 (\d+) 组有可行解。", "Completed $1 · Feasible runs $2."),
    (r"恰用 (\d+) 站", "Stations = $1"),
    (r"(\d+) 解 · 求解 ([\d.]+) s", "Solutions $1 · Solve time $2 s"),
    (r"(\d+) 个构型", "Configurations $1"),
    (r"动态规划中位数：稠密 ([\d.]+) ms / 稀疏 ([\d.]+) ms", "Median DP time · Dense $1 ms / Sparse $2 ms"),
]


PHRASES: dict[str, str] = {
    # These option captions also appear in saved result names and progress messages.
    **{label: _CONTROLS[label] for label in (
        "未标定", "仅手眼标定", "手眼后运动学标定", "MDH-ICOA（位姿 / 固定 Y）", "PoE 运动学与手眼同步标定",
        "随机位姿", "D 最优贪心", "D 最优交换", "条件信息（加权）", "条件信息（无权）", "弱谱优选", "Jia 离散优选",
        "关闭闭环模块", "开环观测", "Lie-ASMC 闭环", "Lie-SMC 固定增益", "微分 IK-P 闭环", "任务空间 PI 闭环",
    )},
    "停止条件：": "Stopping condition · ",
    "；辨识秩 ": " · Rank ",
    "增量收敛": "Step tolerance",
    "代价收敛": "Cost tolerance",
    "未找到下降步": "No descent step",
    "达到迭代上限": "Iteration limit",
    "达到 ICOA 迭代预算": "ICOA iteration limit",
    "闭式解 / 基线": "Closed form / baseline",
    "XYZ / mm：": "XYZ (mm)  ",
    "RxRyRz / °：": "RxRyRz (°)  ",
    "（一组等效欧拉角）": " (one equivalent set of Euler angles)",
    "场景或机器人状态改变，已中止标定": "Calibration stopped after a scene or robot change",
    "用户停止标定计算": "Calibration stopped by user",
    "；已完成条目保留，剩余方法未完成。": ". Completed results were retained. Other methods are unfinished.",
    "MATLAB 计算失败，日志：": "MATLAB failed. See the log below.",
    "标定报告、逐点验证 CSV、参数 JSON / MAT：": "Report, validation CSV and parameter files · ",
    "已启用实际模型偏差 · 同一关节指令": "Plant errors enabled · Identical joint commands",
    "理想参数 · 同一关节指令": "Ideal model · Identical joint commands",
    "TCP 位置差 ": "TCP position difference ",
    "，姿态差 ": ", orientation difference ",
    " · 仿真时间 ": " · Simulation time ",
    "实际 TCP 误差：": "TCP error  ",
    "同点开环参考：": "Open-loop reference  ",
    "实际 RMS：": "Actual RMS  ",
    "；最大位置误差 ": " · Peak position error ",
    "开环参考 RMS：": "Open-loop RMS  ",
    "测量误差：": "Measurement error  ",
    "测量失效，已暂停：": "Paused due to invalid measurements. ",
    "闭环已暂停：": "Feedback paused. ",
    "仿真测量被设置为无效": "Simulated measurements are disabled",
    "请开启光路检测，或关闭测量与光路的关联": "Enable visibility checks or decouple measurements from visibility",
    "等待光路检测结果，请稍后继续执行": "Waiting for visibility checks. Resume when ready",
    "光路检测结果已过期": "Visibility check expired",
    "光路检测不可用": "Visibility check unavailable",
    "激光光路被遮挡": "Laser beam blocked",
    "激光跟踪仪与 STS 尚未对准": "Tracker and STS are misaligned",
    "已导出闭环记录：": "Control log exported to ",
    "（附参数与统计 JSON）": " (includes settings and statistics in JSON)",
    "已暂停，": "Paused, ",
    "正在入轨": "Moving to the start",
    "已暂停，可继续或跳过当前方法": "Paused. Resume or skip this method.",
    "全方法测试已中止：": "Comparison stopped. ",
    "全方法测试未能开始：": "Cannot start comparison. ",
    "对比报告及各方法 CSV：": "Comparison report and CSV files · ",
    "读取「多站位加工规划」当前参数，启动时固定本次实验输入。":
        "Inputs use the current planning settings and stay fixed during the experiment.",
    "J1–J6 速度上限 (°/s) ": "J1–J6 speed limits (°/s) ",
    "构图进程数 自动": "Graph workers · Auto",
    "构图进程数 1（串行）": "Graph workers · 1 (serial)",
    " · 可行 · ": " · Feasible · ",
    " · 无可行解 · ": " · Infeasible · ",
    " · 求解出错 · ": " · Solver error · ",
    " · 已取消 · ": " · Canceled · ",
    " · 已完成 · ": " · Complete · ",
    "站数不限": "Any station count",
    "构图 ": "Graph build ",
    "复核 ": "Verification ",
    "无法启动测试：": "Cannot start tests. ",
    "测试中止：": "Tests stopped. ",
    "已完成的实验组可导出。": "Completed runs can be exported.",
}
