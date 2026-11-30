"""Compact desktop menus and read-only inspectors for existing simulation controls."""
from __future__ import annotations

import html
import time
from pathlib import Path


NATIVE_VIEW_COMMANDS={"场景物体显示":"scene","光照与渲染":"render"}


MENUS = {
    "文件": ("场景文件",),
    "模型": ("工件与平台", "模型缩放", "模型配色", "导入外部模型"),
    "机器人": ("关节控制", "基座安装", "站位与演示", "TCP 设置", "TCP 拖动"),
    "轨迹": ("轨迹管理", "边界与轨迹", "轨迹执行"),
    "测量": ("STS 控制", "STS 安装", "激光跟踪仪"),
    "控制": ("在线闭环", "全方法测试", "参数偏差"),
    "标定": ("系统参数标定", "测量与手眼误差", "机器人参数偏差"),
    "检测": ("碰撞与断光",),
    "视图": ("视角与显示", *NATIVE_VIEW_COMMANDS),
}
PAGES = {
    "场景文件": ("场景保存与读取",),
    "工件与平台": ("蒙皮、夹具与平台",),
    "模型配色": ("模型配色",),
    "模型缩放": ("模型缩放",),
    "导入外部模型": ("外部模型",),
    "关节控制": ("机器人关节",),
    "基座安装": ("机器人基座安装",),
    "站位与演示": ("运动与站位",),
    "TCP 设置": ("TCP 与刀具",),
    "TCP 拖动": ("拖动 TCP 跟随",),
    "边界与轨迹": ("蒙皮边界与轨迹",),
    "轨迹管理": ("轨迹管理",),
    "轨迹执行": ("轨迹执行",),
    "STS 控制": ("STS 主动靶标", "主动靶标与跟踪仪"),
    "STS 安装": ("STS 末端安装",),
    "激光跟踪仪": ("激光跟踪仪 · Radian Pro",),
    "碰撞与断光": ("碰撞与断光检测",),
    "在线闭环": ("在线闭环控制",),
    "全方法测试": ("全方法测试",),
    "参数偏差": ("机器人参数偏差",),
    "系统参数标定": ("系统参数标定",),
    "测量与手眼误差": ("标定测量与手眼误差",),
    "机器人参数偏差": ("机器人参数偏差",),
    "视角与显示": ("视角与显示",),
}
INSPECTORS = ("状态", "属性", "轨迹", "闭环", "对比", "标定", "检测")


def plain(value):
    return str(value).replace("**", "").replace("`", "").strip()


def card(title, text):
    return (f'<section class="skin-readout"><h3>{html.escape(title)}</h3>'
            f'<div class="skin-readout-text">{html.escape(plain(text).replace(chr(10)+chr(10),chr(10)))}</div></section>')


def properties(title, rows):
    items="".join(f'<dt>{html.escape(str(k))}</dt><dd>{html.escape(str(v))}</dd>' for k,v in rows)
    return f'<section class="skin-readout"><h3>{html.escape(title)}</h3><dl>{items}</dl></section>'


class CompactUI:
    def __init__(self, menu):
        self.menu=menu
        self.sim=menu.sim
        g=self.sim.server.gui
        self.menubar=g.add_folder("主菜单",order=-150,expand_by_default=True,visible=False)
        self.commands={}
        with self.menubar:
            g.add_html('<i id="skin-compact-menubar"></i>',order=-100)
            for category,items in MENUS.items():
                handle=g.add_dropdown(category+"菜单",[category,*items],initial_value=category)
                handle.on_update(lambda e,category=category:self.sim.events.put(("menu:command",(category,e.target.value,e.client_id))) if e.client_id is not None else None)
                self.commands[category]=handle
        self.inspector=g.add_folder("属性与状态",order=10002,expand_by_default=True,visible=False)
        with self.inspector:
            g.add_html('<i id="skin-insights-zone"></i>',order=-20)
            self.tabs=g.add_button_group("显示内容",INSPECTORS,order=-10)
            self.tabs.on_click(lambda e:self.sim.events.put(("menu:inspector",e.target.value)) if e.client_id is not None else None)
            self.readout=g.add_html("")
        self._last_html=None
        self._next_update=0.

    def finish(self):
        labels={label for label,_,_ in self.menu.sections}
        self.available={page for page,groups in PAGES.items() if any(group in labels for group in groups)}
        self.available.update(NATIVE_VIEW_COMMANDS)
        for category,handle in self.commands.items():
            handle.options=[category,*(p for p in MENUS[category] if p in self.available)]
            handle.disabled=len(handle.options)==1
        if self.menu.settings["compact_page"] not in self.available:
            self.menu.settings["compact_page"]="轨迹执行"
        # Statuses keep updating while hidden, then appear in the right inspector.
        sim=self.sim
        self.status_handles=[getattr(owner,key) for owner,keys in (
            (sim.geometry,("tcp_status","boundary_status","path_status")),
            (sim.execution,("status_ui",)), (sim.tcp_drag,("status_ui",)),
            (sim.detection,("collision_status","optical_status"))) for key in keys if hasattr(owner,key)]
        self.original_visibility=[h.visible for h in self.status_handles]
        manager=getattr(sim,"path_manager",None)
        if manager is not None:
            self.status_handles.extend((manager.details,))
            self.original_visibility.append(True)
        comparison=getattr(getattr(sim,"closed_loop",None),"comparison",None)
        if comparison is not None:
            self.status_handles.append(comparison.results_ui)
            self.original_visibility.append(True)

    def open_view_settings(self, page, client_id):
        """Open Viser's existing client-local controls, keeping their overrides.

        Viser 1.1.1 has no public Python command for this native panel. Keep the
        small protocol/DOM adapter isolated; never rewrite the installed client.
        """
        from viser import _messages
        client=self.sim.server.get_clients().get(client_id)
        if client is None:return
        source=Path(__file__).with_name("view_settings.js").read_text(encoding="utf-8")
        source=source.replace("__OPEN_RENDER__","true" if NATIVE_VIEW_COMMANDS[page]=="render" else "false")
        client._websock_connection.queue_message(_messages.RunJavascriptMessage(source=source))

    def apply(self, enabled):
        self.menubar.visible=enabled
        self.inspector.visible=enabled
        for handle,visible in zip(self.status_handles,self.original_visibility):
            handle.visible=visible and not enabled
        self._next_update=0.
        if enabled:self.update()

    def update(self):
        if self.menu.settings["mode"]!="compact" or time.monotonic()<self._next_update:return
        self._next_update=time.monotonic()+.2
        sim=self.sim
        tab=self.menu.settings["inspector_page"]
        chosen=self.menu.settings["compact_page"]
        def status(owner,key):
            handle=getattr(owner,key,None)
            return handle.content if handle is not None else "当前场景无此数据"
        def first(text):return plain(text).split("\n\n",1)[0]
        execution_status=sim.execution.status_ui.content
        if execution_status=="在“蒙皮边界与轨迹”中选择已保存轨迹，先规划，再开始执行。":
            execution_status="待规划"
        chunks=[]
        if tab=="状态":
            chunks.append(card("工作站",sim.status.content))
            chunks.append(properties("机器人",[("导轨",f"{sim.rail*1000:.1f} mm"),
                *((f"A{i+1}",f"{q:.3f}°") for i,q in enumerate(sim.arm))]))
            chunks.append(card("轨迹执行",execution_status))
            manager=getattr(sim,"path_manager",None)
            if manager is not None and manager.stage!="idle":
                chunks.append(card("点位定位",manager.status.content))
            loop=getattr(sim,"closed_loop",None)
            if loop is not None and loop.active:
                chunks.append(card("在线闭环",loop.status_ui.content))
            if chosen=="TCP 拖动" or sim.tcp_drag.enabled:chunks.append(card("TCP 随动",sim.tcp_drag.status_ui.content))
            chunks.append(card("碰撞",first(sim.detection.collision_status.content)))
            chunks.append(card("光路",first(sim.detection.optical_status.content)))
        elif tab=="属性":
            tcp=sim.model.tcp_spec
            if tcp:
                chunks.append(properties("TCP · 相对末端法兰",[("参考系",tcp["parent_link"]),
                    *((f"{axis} / mm",f"{v*1000:.3f}") for axis,v in zip("XYZ",tcp["xyz_m"])),
                    *((f"R{axis} / °",f"{v:.3f}") for axis,v in zip("xyz",tcp["rpy_deg"]))]))
            else:chunks.append(card("TCP","尚未定义"))
            setup=sim.config.get("workpiece_setup",{})
            if setup:chunks.append(properties("工件平台",[("高度",f"{setup['platform_height_m']*1000:g} mm"),
                ("长 × 宽",' × '.join(f'{v*1000:g}' for v in setup['platform_size_m'])+' mm')]))
            if chosen=="模型配色" and hasattr(sim,"color_model"):
                chunks.insert(0,properties("当前配色对象",[("模型",sim.color_model.value),("范围",sim.color_scope.value),
                    ("部位",sim.color_part.value),("颜色 RGB",str(tuple(sim.color_rgb.value)))]))
            chunks.append(card("测量系统",sim.status.content))
        elif tab=="轨迹":
            manager=getattr(sim,"path_manager",None)
            if manager is not None:
                chunks.append(card("选中轨迹点",manager.details.content))
                chunks.append(card("点位定位",manager.status.content))
            chunks.append(card("已选边界",status(sim.geometry,"boundary_status")))
            chunks.append(card("轨迹数据",status(sim.geometry,"path_status")))
            chunks.append(properties("执行参数",[("约束",sim.execution.mode_ui.value),
                ("沿轨迹速度",f"{sim.execution.speed_mm_s:g} mm/s")]))
            chunks.append(card("执行结果",execution_status))
        elif tab=="标定":
            calibration=getattr(sim,"calibration",None)
            if calibration is not None:
                chunks.append(card("系统参数标定",calibration.status.content))
                chunks.append(calibration.result_html)
                chunks.append(calibration.parameter_html)
        elif tab=="对比":
            comparison=getattr(getattr(sim,"closed_loop",None),"comparison",None)
            if comparison is not None:
                chunks.append(card("全方法测试",comparison.status.content))
                chunks.append(comparison.result_html)
        elif tab=="闭环":
            loop=getattr(sim,"closed_loop",None)
            if loop is not None:
                chunks.append(card("实际模型参数",loop.error_status.content))
                chunks.append(card("闭环执行",loop.status_ui.content))
                chunks.append(card("轨迹进度",execution_status))
        else:
            chunks.append(card("碰撞结果",sim.detection.collision_status.content))
            chunks.append(card("光路结果",sim.detection.optical_status.content))
        result='<div id="skin-inspector-content">'+''.join(chunks)+'</div>'
        if result!=self._last_html:
            self.readout.content=result
            self._last_html=result
