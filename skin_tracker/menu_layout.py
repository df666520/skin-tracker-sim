"""Workspace presentations of the SAME handles, without rebuilding the scene.

The small root-handle adapter and CSS target the pinned Viser 1.1.1 client.
No installed package, callbacks, input values, or kinematic state are rewritten.
"""
from __future__ import annotations

import html
from contextlib import contextmanager
from pathlib import Path
import viser
from .interface_language import GuiLanguage, LANGUAGES, menu_value
from .compact_layout import (CompactUI, MENUS, PAGES, INSPECTORS, NATIVE_VIEW_COMMANDS, TRANSFER_PAGE,
                             MDG_PAGE, PAPER_MDG_PAGE, MDP_PAGE, workcell_status)


MODES={"简洁软件界面":"compact","左右分区工作台":"workbench","顶部功能区":"ribbon","右侧树状菜单":"sidebar"}
LEFT_PAGES={
    "轨迹":("轨迹管理","蒙皮边界与轨迹","多站位加工规划",MDP_PAGE,TRANSFER_PAGE),
    "工件":("蒙皮、夹具与平台",),
    "模型":("导轨安装","模型缩放","模型配色","外部模型"),
    "场景":("场景保存与读取",),
    "视图":("视角与显示",),
}
RIGHT_PAGES={
    "运行":("轨迹执行","运动与站位"),
    "关节":("机器人关节","机器人基座安装"),
    "TCP":("TCP 与刀具","拖动 TCP 跟随"),
    "STS":("STS 主动靶标","主动靶标与跟踪仪","STS 末端安装"),
    "跟踪仪":("激光跟踪仪 · Radian Pro",),
    "检测":("碰撞与断光检测",),
    "闭环":("在线闭环控制","机器人参数偏差"),
    "对比":("全方法测试",),
    "标定":("系统参数标定","标定测量与手眼误差"),
}
LEFT_LABELS={label for labels in LEFT_PAGES.values() for label in labels}
SECTIONS={
    "总览":("视角与显示",),
    "机器人":("运动与站位","机器人关节","机器人基座安装","TCP 与刀具","拖动 TCP 跟随"),
    "加工轨迹":("轨迹管理","蒙皮边界与轨迹","多站位加工规划",MDP_PAGE,TRANSFER_PAGE,"轨迹执行"),
    "测量跟踪":("STS 主动靶标","主动靶标与跟踪仪","激光跟踪仪 · Radian Pro","STS 末端安装"),
    "布局与模型":("蒙皮、夹具与平台","导轨安装","模型缩放","模型配色","外部模型"),
    "检测":("碰撞与断光检测",),
    "在线控制":("在线闭环控制","全方法测试","机器人参数偏差"),
    "系统标定":("系统参数标定","标定测量与手眼误差","机器人参数偏差"),
    "场景文件":("场景保存与读取",),
}
HINTS={
    "总览":"查看工作站状态与视角，选择顶部功能开始操作。",
    "机器人":"站位 · 关节 · 法兰 TCP · 拖动随动",
    "加工轨迹":"提取边界、定义路径点，并规划和执行轨迹。",
    "测量跟踪":"STS 安装与两轴控制，Radian 自动跟随。",
    "布局与模型":"调整加工平台、导入模型和设置部件配色。",
    "检测":"查看碰撞与光路遮挡，设置采样和暂停选项。",
    "在线控制":"名义 / 实际模型 · 控制方法切换 · 测量反馈与误差对比",
    "系统标定":"参数误差 · 测量采样 · 位姿优选 · 同步标定 · 独立验证",
    "场景文件":"保存当前工作站，或读取已有场景配置。",
}


def validate_menu_layout(value):
    if value is None: value={}
    if not isinstance(value,dict) or set(value)-{"mode","language","section","left_page","right_page","compact_page","inspector_page"}:
        raise ValueError("menu_layout 包含未知选项")
    result={"mode":"compact","language":"zh","section":"总览","left_page":"轨迹","right_page":"运行",
            "compact_page":"轨迹执行","inspector_page":"状态",**value}
    if result["compact_page"] == "两位姿转移规划":
        result["compact_page"] = TRANSFER_PAGE
    if result["mode"] not in MODES.values():
        raise ValueError("菜单模式应为 compact、workbench、ribbon 或 sidebar")
    if result["language"] not in LANGUAGES.values():
        raise ValueError("显示语言应为 zh 或 en")
    if not isinstance(result["section"],str) or result["section"] not in SECTIONS:
        raise ValueError("未知菜单功能分区")
    for field,choices in (("left_page",LEFT_PAGES),("right_page",RIGHT_PAGES),
                          ("compact_page",PAGES),("inspector_page",INSPECTORS)):
        if not isinstance(result[field],str) or result[field] not in choices:
            raise ValueError(f"未知功能页：{field}")
    return result


class MenuLayout:
    def __init__(self,sim):
        self.sim=sim
        self.settings=validate_menu_layout(sim.config.get("menu_layout"))
        g=sim.server.gui
        self.language = GuiLanguage(g)
        self.sections=[]
        self.help_text=[]
        self._css=Path(__file__).with_name("menu_layout.css").read_text(encoding="utf-8")
        self._workspace_css=Path(__file__).with_name("workbench_layout.css").read_text(encoding="utf-8")
        self._compact_css=Path(__file__).with_name("compact_layout.css").read_text(encoding="utf-8")
        self._view_settings_css=Path(__file__).with_name("view_settings.css").read_text(encoding="utf-8")
        self.banner=g.add_html("",order=-300)
        self.mode_ui=sim.watch(g.add_dropdown("菜单模式",list(MODES),
            initial_value=next(k for k,v in MODES.items() if v==self.settings["mode"]),order=-200),"menu:mode")
        self.language_ui=sim.watch(g.add_dropdown("显示语言",list(LANGUAGES),
            initial_value=next(k for k,v in LANGUAGES.items() if v==self.settings["language"]),
            order=-190),"menu:language")
        self.nav=g.add_button_group("功能分区",list(SECTIONS),order=-100)
        self.nav.on_click(lambda event:sim.events.put(("menu:section",event.target.value)) if event.client_id is not None else None)
        self.footer=g.add_html("",order=1e15)
        self._last_feedback=None
        self._last_status=None
        # Transparent in detailed modes; compact mode gathers all controls left.
        self.operations_zone=g.add_folder(None,order=10000,expand_by_default=True)
        with self.operations_zone:
            g.add_html('<i id="skin-operations-zone"></i>',order=-100)
            self.left_zone=g.add_folder(None,order=10000,expand_by_default=True)
            self.right_zone=g.add_folder(None,order=10001,expand_by_default=True)
        self.side_nav={}
        for side,zone,pages in (("left",self.left_zone,LEFT_PAGES),("right",self.right_zone,RIGHT_PAGES)):
            with zone:
                g.add_html(f'<i id="skin-{side}-zone" aria-hidden="true"></i>',order=-20)
                nav=g.add_button_group("管理功能页" if side=="left" else "操作功能页",list(pages),order=-10)
                nav.on_click(lambda event,side=side:sim.events.put(("menu:"+side+"_page",event.target.value)) if event.client_id is not None else None)
                self.side_nav[side]=nav
        self.monitor=g.add_html("",order=-90)
        self.compact=CompactUI(self)

    @contextmanager
    def folder(self,label,**kwargs):
        # The outer container is always open. Sidebar: transparent outer,
        # original collapsible inner. Ribbon: titled outer, transparent inner.
        # This avoids overriding CSS display on an inert/aria-hidden Collapse.
        g=self.sim.server.gui
        zone=self.left_zone if label in LEFT_LABELS else self.right_zone
        with zone:
            outer=g.add_folder(None,expand_by_default=True)
            with outer:
                inner=g.add_folder(label,**kwargs)
        self.sections.append((label,outer,inner))
        with inner:
            yield inner

    def finish(self):
        # Read-only root adapter for the existing introductory/status markdown.
        original=list(self.sim.server.gui._container_handle_from_uuid["root"]._children.values())
        self.root_text=[h for h in original if isinstance(h,viser.GuiMarkdownHandle)]
        self._original_visible={id(h):h.visible for h in self.root_text}
        for index,h in enumerate(self.root_text):
            h.order=20000 if h is self.sim.feedback else index
        self.compact.finish()
        self.apply(place=True)

    def dispatch(self,action,value):
        if action == "menu:open_transfer":
            action, value = "menu:command", ("轨迹", TRANSFER_PAGE)
        if action=="menu:language":
            code=LANGUAGES.get(value,value)
            self.settings=validate_menu_layout({**self.settings,"language":code})
            self.apply(place=False)
        elif action=="menu:mode":
            mode=MODES.get(value,value)
            self.settings=validate_menu_layout({**self.settings,"mode":mode})
            self.apply(place=True)
        elif action=="menu:section":
            value=menu_value(SECTIONS,value)
            self.settings=validate_menu_layout({**self.settings,"section":value})
            self.apply(place=False)
        elif action in {"menu:left_page","menu:right_page"}:
            value=menu_value(LEFT_PAGES if action=="menu:left_page" else RIGHT_PAGES,value)
            self.settings=validate_menu_layout({**self.settings,action.split(":",1)[1]:value})
            self.apply(place=False)
        elif action=="menu:command":
            category,page,*client_ids=value
            if category not in MENUS or page==category:return
            if page not in MENUS[category] or page not in self.compact.available:
                raise ValueError("此场景不支持该功能")
            if page in (MDG_PAGE, PAPER_MDG_PAGE):
                self.sim.multistation.open_mdg(paper=page == PAPER_MDG_PAGE)
                page = "多站位加工规划"
            elif page == "多站位加工规划":
                self.sim.multistation.open_toolpath()
            if page in NATIVE_VIEW_COMMANDS:
                self.compact.commands[category].value=category
                self.compact.open_view_settings(page,client_ids[0] if client_ids else None)
                return
            inspector=("标定" if page in {"系统参数标定","测量与手眼误差","机器人参数偏差"} else "对比" if page=="全方法测试" else "轨迹" if page in MENUS["轨迹"] else
                       "闭环" if page in {"在线闭环","参数偏差"} else
                       "检测" if page=="碰撞与断光" else
                       "属性" if page in {"TCP 设置","工件与平台","模型配色","导入外部模型"} else "状态")
            self.settings=validate_menu_layout({**self.settings,"compact_page":page,"inspector_page":inspector})
            self.compact.commands[category].value=category
            self.apply(place=False)
        elif action=="menu:inspector":
            value=menu_value(INSPECTORS,value,tabs=True)
            self.settings=validate_menu_layout({**self.settings,"inspector_page":value})
            self.apply(place=False)
        else:
            raise ValueError("未知菜单操作")

    def apply(self,*,place):
        ribbon=self.settings["mode"]=="ribbon"
        workbench=self.settings["mode"]=="workbench"
        compact=self.settings["mode"]=="compact"
        section=self.settings["section"]
        g=self.sim.server.gui
        with self.sim.server.atomic():
            self.language_ui.value=next(k for k,v in LANGUAGES.items() if v==self.settings["language"])
            self.language.set_language(self.settings["language"])
            self.mode_ui.value=next(k for k,v in MODES.items() if v==self.settings["mode"])
            self.nav.visible=ribbon
            self.footer.visible=ribbon or workbench or compact
            self.monitor.visible=workbench or compact
            self.sim.multistation.sync_presentation()
            self.operations_zone.label=self.settings["compact_page"] if compact else None
            self.left_zone.label="项目与轨迹管理" if workbench else None
            self.right_zone.label="运动与测量控制" if workbench else None
            for nav in self.side_nav.values(): nav.visible=workbench
            known={label for labels in SECTIONS.values() for label in labels}
            for label,outer,inner in self.sections:
                # Future unclassified controls remain reachable in Overview.
                selected=label in SECTIONS[section] or (section=="总览" and label not in known)
                if workbench:
                    selected=label in LEFT_PAGES[self.settings["left_page"]] or label in RIGHT_PAGES[self.settings["right_page"]]
                    if label not in LEFT_LABELS and not any(label in labels for labels in RIGHT_PAGES.values()):
                        selected=self.settings["right_page"]=="运行"
                if compact:selected=label in PAGES[self.settings["compact_page"]]
                outer.visible=self.settings["mode"]=="sidebar" or selected
                outer.label=label if ribbon or workbench else None
                inner.label=None if ribbon or workbench or compact else label
                if workbench:
                    pages=LEFT_PAGES if label in LEFT_LABELS else RIGHT_PAGES
                    page=self.settings["left_page"] if label in LEFT_LABELS else self.settings["right_page"]
                    outer.order=pages[page].index(label) if label in pages[page] else 100
                else:
                    outer.order=self.sections.index((label,outer,inner))
            for text in self.root_text:
                text.visible=self._original_visible[id(text)] and (self.settings["mode"]=="sidebar" or (ribbon and section=="总览" and text is self.sim.status))
            for text in self.help_text:
                if text not in self.root_text:text.visible=not compact
            self.compact.apply(compact)
            count=sum(outer.visible for _,outer,_ in self.sections)+int(ribbon and section=="总览")
            span=12//max(1,min(4,count))
            workspace_css=self._workspace_css.replace('[data-mode="workbench"]',':is([data-mode="workbench"],[data-mode="compact"])')
            css=((self._css+"\n"+workspace_css+"\n"+self._compact_css+"\n"+self._view_settings_css).replace("__MODE_ID__",self.mode_ui._impl.uuid)
                 .replace("__LANGUAGE_ID__",self.language_ui._impl.uuid)
                 .replace("__PLAN_DETAILS_ID__",self.sim.multistation.details._impl.uuid)
                 .replace("__PLAN_START_ID__",self.sim.multistation.start._impl.uuid)
                 .replace("__STATION_CONFIRM_ID__",self.sim.station_confirm_button._impl.uuid)
                 .replace("__NAV_ID__",self.nav._impl.uuid)
                 .replace("__ACTIVE_INDEX__",str(list(SECTIONS).index(section)+1))
                 .replace("__CARD_SPAN__",str(span))
                 .replace("__LEFT_NAV_ID__",self.side_nav["left"]._impl.uuid)
                 .replace("__RIGHT_NAV_ID__",self.side_nav["right"]._impl.uuid)
                 .replace("__LEFT_INDEX__",str(list(LEFT_PAGES).index(self.settings["left_page"])+1))
                 .replace("__RIGHT_INDEX__",str(list(RIGHT_PAGES).index(self.settings["right_page"])+1))
                 .replace("__INSPECTOR_NAV_ID__",self.compact.tabs._impl.uuid)
                 .replace("__INSPECTOR_INDEX__",str(INSPECTORS.index(self.settings["inspector_page"])+1)))
            title="蒙皮机器人加工仿真" if workbench or compact else section
            subtitle="" if compact else "SCENE  /  TOOLPATH  /  CONTROL" if workbench else HINTS[section]
            self.banner.content=(f'<style>{css}</style><div id="skin-menu-marker" data-mode="{self.settings["mode"]}" lang="{self.settings["language"]}">'
                f'<strong>{html.escape(title)}</strong><span>{html.escape(subtitle)}</span></div>')
            if place:
                # Explicit placement also handles a client-rearranged/minimized panel.
                if workbench or compact:
                    g.main_panel.float(x=0,y=0,width=1200,height=800)
                elif ribbon:
                    g.main_panel.float(x=12,y=12,width=1200,height=370)
                else:
                    g.main_panel.dock_right()
                    g.main_panel.set_width(360)
                g.main_panel.expand()
            self.sim.config["menu_layout"]=self.settings.copy()
            self.update()

    def update(self):
        feedback=self.sim.feedback.content
        if feedback!=self._last_feedback:
            self._last_feedback=feedback
            plain=feedback.replace("**","").replace("`","").replace("\n"," ")
            self.footer.content=f'<div id="skin-menu-footer" role="status" title="{html.escape(plain,quote=True)}">{html.escape(plain)}</div>'
        status=workcell_status(self.sim)
        if status!=self._last_status:
            self._last_status=status
            lines=[line.strip() for line in status.replace("**","").splitlines() if line.strip()]
            summary=" · ".join(lines[:2])
            self.monitor.content=f'<div id="skin-workbench-status" title="{html.escape(chr(10).join(lines),quote=True)}"><span>三维仿真</span>{html.escape(summary)}</div>'
        self.compact.update()


def menu_folder(sim,label,**kwargs):
    """Top-level section helper; retains compatibility with standalone modules."""
    menu=getattr(sim,"menu",None)
    return (menu.folder(label,**kwargs) if menu is not None
            else sim.server.gui.add_folder(label,**kwargs))


def menu_help(sim,content):
    """Instructional prose is retained in detailed modes only."""
    handle=sim.server.gui.add_markdown(content)
    menu=getattr(sim,"menu",None)
    if isinstance(menu,MenuLayout):menu.help_text.append(handle)
    return handle
