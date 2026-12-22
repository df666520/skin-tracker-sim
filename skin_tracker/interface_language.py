"""Display language for the pinned Viser 1.1.1 GUI.

The simulator keys selections, plans and callbacks by the original strings.
Project display properties at the GUI boundary, leaving handles and saved
scene data untouched. Mantine Select supports distinct label/value pairs.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import html
import re

from viser import _messages

from . import analysis_english, control_english, planner_english


LANGUAGES = {"中文": "zh", "English": "en"}
_HAN = re.compile(r"[\u3400-\u9fff]")
_EXACT = {
    **control_english.EXACT, **analysis_english.EXACT, **planner_english.EXACT,
    "蒙皮机器人加工仿真": "Robotic Skin Panel Machining",
    "菜单模式": "Layout", "显示语言": "Language",
    "简洁软件界面": "Compact", "左右分区工作台": "Workbench",
    "顶部功能区": "Ribbon", "右侧树状菜单": "Sidebar",
    "项目与轨迹管理": "Project and toolpaths", "运动与测量控制": "Motion and tracking",
    "功能分区": "Sections", "管理功能页": "Project", "操作功能页": "Operations",
    "主菜单": "Main menu", "显示内容": "Inspector tabs", "属性与状态": "Properties and status",
    "文件": "File", "模型": "Model", "机器人": "Robot", "轨迹": "Toolpath", "测量": "Tracking",
    "控制": "Control", "标定": "Calibration", "检测": "Checks", "视图": "View",
    "场景文件": "Scene files", "工件与平台": "Workpiece and fixture", "导轨安装": "Rail setup",
    "模型缩放": "Model scale", "模型配色": "Model colors", "导入外部模型": "Import model",
    "关节控制": "Joint control", "基座安装": "Base mounting", "站位与演示": "Stations and demo",
    "TCP 设置": "TCP setup", "TCP 拖动": "Drag TCP", "轨迹管理": "Toolpath manager",
    "边界与轨迹": "Boundaries and toolpaths", "多站位加工规划": "Multi-station planning",
    "论文 MDG 求解": "Full toolpath planning", "MDG 求解": "MDG for straight segments",
    "MDP 测试": "MDP experiments", "无碰撞无断光路径规划": "Collision-free motion with tracking",
    "轨迹执行": "Toolpath execution", "STS 控制": "STS control", "STS 安装": "STS mounting",
    "激光跟踪仪": "Laser tracker", "在线闭环": "Closed-loop control",
    "全方法测试": "Controller comparison", "参数偏差": "Parameter errors",
    "系统参数标定": "System calibration", "测量与手眼误差": "Measurement and hand–eye errors",
    "机器人参数偏差": "Robot parameter errors", "碰撞与断光": "Collisions and occlusion",
    "视角与显示": "Camera and display", "场景物体显示": "Scene visibility",
    "光照与渲染": "Lighting and rendering", "总览": "Overview", "测量跟踪": "Tracking",
    "布局与模型": "Layout and models", "在线控制": "Control", "系统标定": "Calibration",
    "工件": "Workpiece", "场景": "Scene", "运行": "Run", "关节": "Joints", "跟踪仪": "Tracker",
    "状态": "Status", "属性": "Properties", "闭环": "Control", "对比": "Comparison",
    "三维仿真": "3D view", "工作站": "Workcell", "导轨": "Rail", "碰撞": "Collision",
    "光路": "Line of sight", "TCP 随动": "TCP motion", "参考系": "Reference frame",
    "测量系统": "Tracking system", "TCP · 相对末端法兰": "TCP relative to flange",
    "高度": "Height", "工件平台": "Workpiece platform", "长 × 宽": "Length × width",
    "多站位规划": "Planning status", "多站位仿真": "Playback",
    "选中轨迹点": "Selected toolpath point", "点位定位": "Point selection",
    "已选边界": "Selected boundary", "轨迹数据": "Toolpath data",
    "执行参数": "Execution settings", "执行结果": "Execution status",
    "约束": "Constraint", "沿轨迹速度": "Feed rate", "仅 TCP 位置 XYZ": "TCP position only",
    "碰撞结果": "Collision check", "光路结果": "Line of sight", "轨迹进度": "Progress",
    "当前场景无此数据": "Unavailable in this scene.", "待规划": "Ready to plan",
    "已切换到手动操作，请重新规划": "Manual control active. Replan before execution.",
    "展开轨迹，单击预览点位，双击定位机器人。": "Click a point to preview it. Double-click to position the robot.",
    "尚未选择轨迹点。": "No point selected.", "边界拾取已关闭。": "Boundary selection is off.",
    "已取消多站位规划。": "Planning canceled.", "请选择轮廓并开始规划。": "Ready for planning.",
    "轮廓、安装、参数或站位已更改，请重新规划。": "Planning inputs changed. Run the planner again.",
    "输入已更改，请重新规划。": "Inputs changed. Run the planner again.",
    "已加载 STS 与 Radian Pro，支持双方两轴联动。": "STS and Radian Pro loaded. Dual-axis tracking available.",
    "本次采样未检出碰撞": "No collision detected at this sample.",
    "通光：本次采样无遮挡且双方几何对准": "Line of sight clear. Tracker and target aligned.",
    "本次采样无遮挡，但双方尚未完全对准": "Line of sight clear. Alignment incomplete.",
    "断光：光路被遮挡": "Optical path blocked.", "场景已读取。": "Scene loaded.",
    "实际模型参数": "Actual model parameters", "闭环执行": "Closed-loop execution",
    "查看工作站状态与视角，选择顶部功能开始操作。": "Select a section to view the workcell controls.",
    "站位 · 关节 · 法兰 TCP · 拖动随动": "Stations · Joints · Flange TCP · Interactive motion",
    "提取边界、定义路径点，并规划和执行轨迹。": "Extract boundaries, define points, then plan and run the toolpath.",
    "STS 安装与两轴控制，Radian 自动跟随。": "STS mounting, two-axis control and Radian tracking.",
    "调整加工平台、导入模型和设置部件配色。": "Set up the platform, import models and adjust colors.",
    "查看碰撞与光路遮挡，设置采样和暂停选项。": "Check collisions and occlusion. Configure sampling and pause options.",
    "名义 / 实际模型 · 控制方法切换 · 测量反馈与误差对比": "Models · Controllers · Feedback and error comparison",
    "参数误差 · 测量采样 · 位姿优选 · 同步标定 · 独立验证": "Errors · Sampling · Pose selection · Calibration · Validation",
    "保存当前工作站，或读取已有场景配置。": "Save the workcell or load a scene.",
    "机器人多站位加工 · 交互原型": "Multi-station robotic machining",
    "**机器人多站位加工 · 交互原型**": "**Multi-station robotic machining**",
    "在“蒙皮边界与轨迹”中选择已保存轨迹，先规划，再开始执行。":
        "Select a saved toolpath under Skin boundary and toolpath, then plan and run it.",
    "导轨固定在开始规划时的位置。入轨阶段为限速关节空间定位，随后按轨迹弧长播放。"
    "仅位置模式不约束姿态；法向模式约束 TCP +Z，绕 Z 转角自由。"
    "规划检查运动学与关节限位；运动中的碰撞和遮挡结果见检测面板，不自动避障。":
        "The rail stays at its initial position. The robot approaches at limited joint speeds, "
        "then follows the path by arc length. Position mode leaves orientation free. Normal mode "
        "aligns TCP +Z and allows free roll. Planning checks kinematics and joint limits. "
        "The Checks panel reports collisions and occlusion during motion. There is no automatic avoidance.",
    "双击点位或按 Enter 按该轨迹定义求解：位置、位置＋法向或完整位姿。"
    "导轨保持当前站位，使用当前仿真机器人（含已应用参数偏差）与 TCP 求解。"
    "未找到满足关节限位和容差的解时保持当前位置。定位为限速关节空间运动，"
    "不保证 TCP 沿直线接近；启用碰撞暂停时沿用检测面板的离散检测，不自动避障。":
        "Double-click a point or press Enter to solve for position, position and normal, or full pose. "
        "The rail stays fixed. The solver uses the current TCP and applied robot errors. "
        "If no solution meets joint limits and tolerances, the robot stays in place. "
        "Speed-limited joint motion can produce a curved TCP approach. "
        "Collision pause uses discrete checks without automatic avoidance.",
    "导轨固定；不可达目标保持最后有效姿态。大幅改变解支会被拒绝，请分段拖动。"
    "碰撞结果见碰撞与断光检测面板；随动不自动避障。":
        "The rail stays fixed. Unreachable targets retain the last valid pose. Drag in small steps "
        "to avoid large IK branch changes. Check collisions in the Checks panel. Dragging has no automatic avoidance.",
    "红框：碰撞部件；红点：最先遮光位置。隐藏显示的零件仍参与检测。":
        "Red boxes mark colliding parts. A red dot marks the first obstruction. Hidden parts remain in the checks.",
    "按离散状态采样；暂停发生在检出后，不是连续碰撞避障。":
        "Checks use discrete samples. Motion pauses after detection. Continuous collision avoidance is unavailable.",
    "跳过光心附近指定长度，以处理光心位于光学窗口内部的情况；范围内的障碍也会被忽略，请按模型核对。":
        "The excluded lengths accommodate optical centers inside windows. Verify the margins against the model. "
        "Obstacles inside these margins are ignored.",
    "当前 STS p0019 与 Radian p0024 为已核查的光学窗口，仅在几何指纹匹配时透光；仍参与碰撞检测。其余零件均按不透明处理。":
        "The verified STS p0019 and Radian p0024 windows transmit light only when their geometry matches. "
        "They remain in collision checks. All other parts are opaque.",
    "删除所选整条轨迹及其全部点位，并保存当前场景": "Delete the selected toolpath and all its points, then save the scene.",
    "**TCP 已定义**，可修改位姿后点击“应用 TCP 位姿”。": "**TCP defined.** Edit the pose and click Apply TCP pose.",
    "STS 转轴、六向轴标签、光学中心、安装基准、接收方向，以及跟踪仪光学坐标与标注。":
        "Show STS axes, direction labels, optical center, mounting datum, receiver axis and tracker annotations.",
    "运行服务器本机的 STL / OBJ / GLB / glTF / PLY 文件路径":
        "Path to an STL, OBJ, GLB, glTF or PLY file on the simulation host.",
    "滑台与光学跟踪": "Carriage and optical tracking", "已验证路径": "Verified path",
    "滑台起点": "Start position", "滑台终点": "End position", "校验样点": "Samples", "搜索迭代": "Iterations",
    "当前配色对象": "Color selection", "范围": "Scope", "部位": "Part", "颜色 RGB": "Color (RGB)",
    "导轨固定部分 · g001": "Rail base · g001", "滑台与拖链 · g002": "Carriage and cable carrier · g002",
}
# Narrow inspector tabs use shorter captions than full menu entries.
_TABS = {"状态": "State", "属性": "Info", "轨迹": "Path", "闭环": "Loop",
         "对比": "Tests", "标定": "Cal.", "检测": "Check"}
_PHRASES = {
    **control_english.PHRASES, **analysis_english.PHRASES, **planner_english.PHRASES,
    "双方几何对准": "Tracker and target aligned", "几何对准": "Aligned",
    "未完全对准": "Alignment incomplete", "未对准 / 超出范围": "Misaligned or out of range",
    "方向未定义": "Direction undefined", "手动控制": "Manual control", "规划回放": "Playback",
    " · 导轨 ": " · Rail ", " · 偏差 ": " · Error ", " · 出光 ": " · Emission axis ",
    " · 接收方向 ": " · Receiver axis ", "（按当前选轴计算）": " (selected axis)",
    "跟踪仪 自动": "Tracker auto", "跟踪仪 手动": "Tracker manual",
    "STS 自动": "STS auto", "STS 手动": "STS manual",
    "世界 XYZ / mm：": "World XYZ (mm)  ", "世界法向：": "World normal  ",
    "世界等效 Rx / Ry / Rz · °：": "World Rx / Ry / Rz (°)  ",
    "完整位姿": "Full pose", "位置＋法向": "Position and normal",
    "蒙皮边界": "Skin boundary", "检测到碰撞，自动运动已暂停：": "Collision detected. Motion paused. ",
    "请调整关节或目标位置后再启动。": "Adjust the joints or target before restarting.",
    "电主轴及刀具": "Spindle and tool", "蒙皮": "Skin panel", "夹具": "Fixture",
    "发现碰撞：自碰撞 ": "Self-collisions ", " 对 / 环境碰撞 ": " / Environment collisions ",
    "轨迹执行中断": "Execution interrupted", "操作未完成": "Action failed",
    "已到站": "Station reached", "请先规划": "Plan first",
}
_PATTERNS = [
    (r"^\*\*([123]) · (.+?)\*\* · \*\*(\d+) 个轨迹点\*\* · 第 \*\*(\d+)\*\* 点 · 总长 \*\*([\d.]+) mm\*\*。",
     "**$1 · $2** · **$3 points** · Point **$4** · Length **$5 mm**"),
    (r"(\d+) 个轨迹点 · 第 (\d+) 点 · 总长 ([\d.]+) mm。", r"$1 points · Point $2 · Length $3 mm"),
    (r"^3 · 完整位姿 · ", "Full pose · "),
    (r"^2 · 位置＋法向 · ", "Position and normal · "),
    (r"^1 · 位置 XYZ · ", "Position · "),
    (r"^已选 (\S+) · 闭合 · 长度约 ([\d.]+) mm。", "$1 · Closed · Approx. length $2 mm"),
    (r"^已选 (\S+) · 开放 · 长度约 ([\d.]+) mm。", "$1 · Open · Approx. length $2 mm"),
    (r"^已选 \*\*(.+?)\*\* · 闭合 · 长度约 \*\*([\d.]+) mm\*\*。", "**$1** · Closed · Approx. length **$2 mm**"),
    (r"^已选 \*\*(.+?)\*\* · 开放 · 长度约 \*\*([\d.]+) mm\*\*。", "**$1** · Open · Approx. length **$2 mm**"),
    (r"已选中第 (\d+) 个轨迹点", "Selected point $1"),
    *planner_english.PATTERNS, *analysis_english.PATTERNS, *control_english.PATTERNS,
]
_RULES = [(re.compile(p), re.sub(r"\$(\d+)", r"\\g<\1>", v)) for p, v in _PATTERNS]
_WORDS = re.compile("|".join(map(re.escape, sorted(_PHRASES, key=len, reverse=True))))


@lru_cache(maxsize=2048)
def english(text):
    """Translate interface text only, preserving identifiers and numeric precision."""
    if not text or not _HAN.search(text) or text == "中文":
        return text
    key = text.strip()
    if key in _EXACT:
        return text.replace(key, _EXACT[key], 1)
    if key.endswith("菜单") and key[:-2] in _EXACT:
        return _EXACT[key[:-2]] + " menu"
    value = text
    for pattern, replacement in _RULES:
        value = pattern.sub(replacement, value)
    value = _WORDS.sub(lambda match: _PHRASES[match.group()], value)
    if value != text and not _HAN.search(value):
        value = value.translate(str.maketrans({"，": ", ", "。": ".", "：": ": ", "（": " (", "）": ")", "、": ", "}))
    return value


def _markup(source):
    # Keep data attributes, markup, CSS, and escaped user content intact.
    def translate(match):
        text = match.group()
        if not _HAN.search(text) or text.startswith("<style"):
            return text
        if text.startswith("<"):
            def title(part):
                lines = html.unescape(part[1]).split("\n")
                return 'title="' + html.escape("\n".join(english(line) for line in lines), quote=True) + '"'
            return re.sub(r'\btitle="([^"]*)"', title, text)
        return html.escape(english(html.unescape(text)), quote=False)
    return re.sub(r"<style\b[^>]*>.*?</style>|<[^>]*>|[^<]+", translate, source, flags=re.S)


def menu_value(options, value, *, tabs=False):
    """Button groups post the caption, whereas dropdowns post the original key."""
    return next((key for key in options if (_TABS[key] if tabs else english(key)) == value), value)


class GuiLanguage:
    """Translate only outgoing Viser GUI captions. No mutation of component props."""
    _fields = ("label", "hint", "options", "_markdown", "content")

    def __init__(self, gui):
        self.gui = gui
        self.enabled = False
        # Scene reloads reuse this GuiApi. Do not stack language adapters.
        transport = gui._websock_interface
        self.transport = transport.transport if isinstance(transport, GuiLanguage) else transport
        gui._websock_interface = self

    def __getattr__(self, name):
        return getattr(self.transport, name)

    def _display(self, props, key, value):
        if key == "options":
            if isinstance(props, _messages.GuiDropdownProps):
                if all(english(v) == v for v in value):
                    return value
                return tuple({"value": v, "label": english(v)} for v in value)
            if isinstance(props, _messages.GuiButtonGroupProps):
                return tuple(_TABS[v] if props.label == "显示内容" else english(v) for v in value)
        if isinstance(value, str):
            if key == "content":
                return _markup(value)
            if key == "_markdown":
                return "\n".join(english(line) for line in value.split("\n"))
            return english(value)
        return value

    def queue_message(self, message):
        if self.enabled and isinstance(message, _messages.GuiUpdateMessage):
            if any(k in self._fields for k in message.updates):
                handle = self.gui._gui_input_handle_from_uuid.get(message.uuid)
                props = handle._impl.props if handle is not None else None
                message = replace(message, updates={
                    k: self._display(props, k, v) if k in self._fields else v
                    for k, v in message.updates.items()})
        return self.transport.queue_message(message)

    def set_language(self, code):
        if self.enabled == (code == "en"):
            return
        self.enabled = code == "en"
        for container in tuple(self.gui._container_handle_from_uuid.values()):
            for handle in tuple(container._children.values()):
                impl = getattr(handle, "_impl", None)
                if impl is None or not hasattr(impl, "props"):
                    continue
                for key in self._fields:
                    value = getattr(impl.props, key, None)
                    if value is None:
                        continue
                    display = self._display(impl.props, key, value)
                    if display != value:
                        self.transport.queue_message(_messages.GuiUpdateMessage(
                            impl.uuid, {key: display if self.enabled else value}))
