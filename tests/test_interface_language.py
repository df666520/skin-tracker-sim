"""Check presentation-only language changes with Viser's actual GUI messages."""
from types import SimpleNamespace

import pytest
from viser import _messages

from skin_tracker.compact_layout import INSPECTORS, MENUS
from skin_tracker.interface_language import GuiLanguage, english, menu_value, _markup
from skin_tracker.menu_layout import SECTIONS, LEFT_PAGES, RIGHT_PAGES, validate_menu_layout


def test_language_defaults_and_round_trip_scene_preferences():
    settings = validate_menu_layout({"mode": "compact", "compact_page": "多站位加工规划"})
    assert settings["language"] == "zh"
    settings["language"] = "en"
    assert validate_menu_layout(settings) == settings
    with pytest.raises(ValueError):
        validate_menu_layout({"language": "invalid"})


def test_menu_keys_remain_unambiguous_and_tabs_round_trip():
    for choices in (SECTIONS, LEFT_PAGES, RIGHT_PAGES, *MENUS.values()):
        for key in choices:
            caption = english(key)
            assert caption and not any("\u3400" <= char <= "\u9fff" for char in caption)
            assert menu_value(choices, caption) == key
    groups = _messages.GuiButtonGroupProps(0, "显示内容", None, True, False, INSPECTORS)
    language = GuiLanguage(SimpleNamespace(_websock_interface=None))
    captions = language._display(groups, "options", groups.options)
    assert tuple(menu_value(INSPECTORS, key, tabs=True) for key in captions) == INSPECTORS


def test_gui_updates_preserve_option_keys_and_restore_the_latest_content():
    sent = []
    props = _messages.GuiDropdownProps(0, "图结构", None, True, False, ("同图对比（稠密 / 稀疏）", "稀疏图（站位聚合）"))
    handle = SimpleNamespace(_impl=SimpleNamespace(uuid="graph", props=props))
    handles = {"graph": handle}
    gui = SimpleNamespace(_websock_interface=SimpleNamespace(queue_message=sent.append),
                          _gui_input_handle_from_uuid=handles,
                          _container_handle_from_uuid={"root": SimpleNamespace(_children=handles)})
    lang = GuiLanguage(gui)
    lang.set_language("en")
    assert sent[-1].updates["options"][0] == {"label": "Dense vs. sparse", "value": props.options[0]}
    assert props.label == "图结构" and sent[0].updates["label"] == "Graph"
    props.label = "求解方法"
    msg = _messages.GuiUpdateMessage("graph", {"label": props.label, "value": "同图对比（稠密 / 稀疏）"})
    gui._websock_interface.queue_message(msg)
    assert sent[-1].updates == {"label": "Method", "value": props.options[0]}
    assert msg.updates["label"] == "求解方法"
    lang.set_language("zh")
    assert sent[-2].updates["label"] == "求解方法" and sent[-1].updates["options"] == props.options
    # Scene reload creates another menu on the same GUI.
    assert GuiLanguage(gui).transport is lang.transport


def test_dynamic_status_and_html_keep_numbers_identifiers_and_escaping():
    assert english("蒙皮边界 · p_83d909ee") == "Skin boundary · p_83d909ee"
    assert english("已选 f0002 · 闭合 · 长度约 5350.29 mm。") == "f0002 · Closed · Approx. length 5350.29 mm"
    assert english("世界法向：-0.00000, 0.46220, 0.88678").endswith("-0.00000, 0.46220, 0.88678")
    assert "Motion paused" in english("检测到碰撞，自动运动已暂停：电主轴及刀具 ↔ 蒙皮。")
    body = '<style>[value="轨迹"] {color:red}</style><span data-path="轨迹" title="图结构">蒙皮边界 &lt;X&gt;</span>'
    assert _markup(body) == ('<style>[value="轨迹"] {color:red}</style>'
                             '<span data-path="轨迹" title="Graph">Skin boundary &lt;X&gt;</span>')
