from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from pokemon_recorder.live.semantic import LiveSemanticParser, parse_texts


def test_parse_move_used_from_split_lines() -> None:
    events = parse_texts(5580, 186.0, ["铝钢桥龙使出了", "电光束！"])

    assert len(events) == 1
    assert events[0].kind == "move_used"
    assert events[0].actor == "铝钢桥龙"
    assert events[0].move == "电光束"
    assert events[0].damage is None


def test_parse_move_used_from_combined_line() -> None:
    events = parse_texts(5580, 186.0, ["大嘴鸥使出了暴风！"])

    assert len(events) == 1
    assert events[0].kind == "move_used"
    assert events[0].actor == "大嘴鸥"
    assert events[0].move == "暴风"
    assert events[0].uncertain is False


def test_parse_combined_move_and_damage_line() -> None:
    events = parse_texts(5580, 186.0, ["大嘴鸥使出了暴风！造成 42 伤害"])

    assert [event.kind for event in events] == ["move_used", "damage"]
    assert events[0].move == "暴风"
    assert events[0].damage == 42
    assert events[1].actor == "大嘴鸥"
    assert events[1].move == "暴风"
    assert events[1].damage == 42


def test_attach_damage_to_nearest_prior_move() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(10, 1.0, ["铝钢桥龙使出了", "电光束！"])
    second = parser.feed(11, 1.5, ["造成 42 伤害"])

    assert first[0].damage == 42
    assert second[0].kind == "damage"
    assert second[0].damage == 42


def test_parse_flinch_and_effect_events() -> None:
    flinch = parse_texts(6090, 203.0, ["大嘴鸥", "畏缩了，无法使出招式！"])
    stat = parse_texts(5820, 194.0, ["铝钢桥龙的", "特攻提高了！"])

    assert flinch[0].kind == "flinch"
    assert flinch[0].actor == "大嘴鸥"
    assert "畏缩" in (flinch[0].effect or "")
    assert stat[0].kind == "stat_change"
    assert stat[0].actor == "铝钢桥龙"


def test_short_effect_lines_are_not_parsed_as_moves() -> None:
    events = parse_texts(6200, 206.0, ["效果绝佳！", "命中要害！"])

    assert [event.kind for event in events] == ["effect", "effect"]
    assert all(event.move is None for event in events)
    assert all(event.actor is None for event in events)


def test_exact_pokemon_name_is_not_parsed_as_move() -> None:
    events = parse_texts(5760, 192.0, ["铝钢桥龙", "吸收了电力！"])

    assert len(events) == 1
    assert events[0].kind == "effect"
    assert events[0].actor == "铝钢桥龙"


def test_parser_marks_uncertain_when_actor_or_target_missing() -> None:
    parser = LiveSemanticParser()
    events = parser.feed(20, 2.0, ["电光束！", "造成 27 伤害"])

    assert events
    assert events[0].kind == "move_used"
    assert events[0].move == "电光束"
    assert events[0].damage == 27
    assert events[0].uncertain is True


def test_repeated_same_move_after_dedupe_window_is_emitted_again() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(5580, 186.0, ["铝钢桥龙使出了", "电光束！"])
    second = parser.feed(8250, 275.0, ["铝钢桥龙使出了", "电光束！"])

    assert [event.move for event in first] == ["电光束"]
    assert [event.move for event in second] == ["电光束"]


def test_nearby_bare_duplicate_move_name_is_suppressed() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(9900, 330.0, ["来悲粗茶使出了", "守住!"])
    second = parser.feed(9930, 331.0, ["守住！"])

    assert [event.move for event in first] == ["守住"]
    assert second == []


def test_switch_faint_miss_and_protect_text_are_effects_not_moves() -> None:
    parser = LiveSemanticParser()
    events = [
        *parser.feed(7740, 258.0, ["大嘴鸥,", "回来！"]),
        *parser.feed(7860, 262.0, ["上吧！来悲粗茶！"]),
        *parser.feed(8730, 291.0, ["对手的袋兽倒下了！"]),
        *parser.feed(8940, 298.0, ["没有击中铝钢桥龙！"]),
        *parser.feed(9990, 333.0, ["来悲粗茶", "摆出了防守的架势！"]),
        *parser.feed(10200, 340.0, ["对手的狠辣椒", "变得万众瞩目了！"]),
        *parser.feed(10350, 345.0, ["来悲粗茶", "在攻击中守护住了自己！"]),
    ]

    assert [event.kind for event in events] == ["effect"] * 7
    assert all(event.move is None for event in events)
    assert [event.actor for event in events] == [
        "大嘴鸥",
        "来悲粗茶",
        "袋兽",
        None,
        "来悲粗茶",
        "狠辣椒",
        "来悲粗茶",
    ]
    assert events[3].target == "铝钢桥龙"


def test_tea_heal_text_is_effect_not_move() -> None:
    events = parse_texts(8010, 267.0, ["铝钢桥龙喝光了", "来悲粗茶泡的茶！"])

    assert [event.kind for event in events] == ["effect", "effect"]
    assert all(event.move is None for event in events)
    assert events[0].actor == "铝钢桥龙"


def test_repeated_single_character_noise_is_not_fuzzy_matched_as_move() -> None:
    events = parse_texts(7800, 260.0, ["电电电"])

    assert events == []


def test_nearby_duplicate_move_after_damage_is_suppressed() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(10, 0.0, ["大嘴鸥使出了暴风！"])
    damage = parser.feed(11, 1.0, ["造成 42 伤害"])
    duplicate = parser.feed(12, 2.0, ["大嘴鸥使出了暴风！"])

    assert [event.kind for event in first] == ["move_used"]
    assert [event.kind for event in damage] == ["damage"]
    assert duplicate == []


def test_common_status_text_is_not_fuzzy_matched_as_move() -> None:
    parser = LiveSemanticParser()
    events = [
        *parser.feed(10, 1.0, ["下雨了"]),
        *parser.feed(11, 2.0, ["开始下雨了"]),
        *parser.feed(12, 3.0, ["特性发动"]),
        *parser.feed(13, 4.0, ["宝可梦"]),
    ]

    assert events == []


def test_actorless_duplicate_effect_after_actor_effect_is_suppressed() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(100, 10.0, ["铝钢桥龙", "吸收了电力！"])
    second = parser.feed(130, 11.0, ["吸收了电力！"])

    assert len(first) == 1
    assert first[0].actor == "铝钢桥龙"
    assert second == []


def test_actorless_duplicate_effect_after_dedupe_window_is_emitted() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(100, 10.0, ["铝钢桥龙", "吸收了电力！"])
    second = parser.feed(300, 16.0, ["吸收了电力！"])

    assert len(first) == 1
    assert len(second) == 1
    assert second[0].actor is None
    assert second[0].uncertain is True


def test_actorless_duplicate_effect_preserves_different_effect_text() -> None:
    parser = LiveSemanticParser()
    first = parser.feed(100, 10.0, ["铝钢桥龙", "吸收了电力！"])
    second = parser.feed(130, 11.0, ["效果绝佳！"])

    assert len(first) == 1
    assert len(second) == 1
    assert second[0].effect == "效果绝佳"


def test_qa_protection_text_is_effect_not_actorless_move() -> None:
    parser = LiveSemanticParser()
    move = parser.feed(25620, 854.0, ["大嘴鸥使出了", "广域防守！"])
    protection = parser.feed(25770, 859.0, ["广域防守的保护！"])
    quick_guard = parser.feed(25785, 859.5, ["快速防守的保护！"])

    assert [event.kind for event in move] == ["move_used"]
    assert move[0].actor == "大嘴鸥"
    assert move[0].move == "广域防守"
    assert [event.kind for event in protection] == ["effect"]
    assert protection[0].move is None
    assert protection[0].effect == "广域防守的保护"
    assert [event.kind for event in quick_guard] == ["effect"]
    assert quick_guard[0].move is None
    assert quick_guard[0].effect == "快速防守的保护"


def test_qa_tailwind_lifecycle_text_is_effect_not_actorless_move() -> None:
    parser = LiveSemanticParser()
    started = parser.feed(25950, 865.0, ["吹起了顺风！"])
    stopped = parser.feed(35430, 1181.0, ["对手的顺风停止了！"])

    assert [event.kind for event in started] == ["effect"]
    assert started[0].move is None
    assert started[0].effect == "吹起了顺风"
    assert [event.kind for event in stopped] == ["effect"]
    assert stopped[0].move is None
    assert stopped[0].effect == "对手的顺风停止了"


def test_qa_multiline_switch_fragments_do_not_emit_bare_or_short_actor_events() -> None:
    events = parse_texts(61035, 2034.5, ["上吧", "巨钳螳螂", "炽焰咆哮虎", "上吧！目"])

    assert [event.kind for event in events] == ["switch", "switch"]
    assert [(event.actor, event.side, event.slot) for event in events] == [
        ("巨钳螳螂", "player1", "active"),
        ("炽焰咆哮虎", "player1", "ally"),
    ]


def test_parse_player_send_out_events_from_multiline_live_ocr() -> None:
    events = parse_texts(4458, 891.6, ["上吧！", "晶光花!", "风妖精!"])

    assert [event.kind for event in events] == ["switch", "switch"]
    assert [(event.actor, event.side, event.slot) for event in events] == [
        ("晶光花", "player1", "active"),
        ("风妖精", "player1", "ally"),
    ]


def test_parse_player_send_out_events_from_combined_double_line() -> None:
    events = parse_texts(4458, 891.6, ["上吧！晶光花！风妖精!"])

    assert [event.kind for event in events] == ["switch", "switch"]
    assert [(event.actor, event.side, event.slot) for event in events] == [
        ("晶光花", "player1", "active"),
        ("风妖精", "player1", "ally"),
    ]


def test_single_send_out_does_not_guess_doubles_slot() -> None:
    events = parse_texts(7860, 262.0, ["上吧！来悲粗茶！"])

    assert not any(event.kind == "switch" for event in events)


def test_parse_opponent_send_out_events_when_species_names_are_visible() -> None:
    events = parse_texts(4470, 149.0, ["对手派出了", "袋兽", "狠辣椒"])

    assert [event.kind for event in events] == ["switch", "switch"]
    assert [(event.actor, event.side, event.slot) for event in events] == [
        ("袋兽", "player2", "active"),
        ("狠辣椒", "player2", "ally"),
    ]


def test_parse_opponent_send_out_nicknames_without_guessing_species() -> None:
    events = parse_texts(4374, 874.8, ["Raaf派出了Aquamarine", "和SatoruGojo!"])

    assert [event.kind for event in events] == ["switch", "switch"]
    assert [
        (event.actor, event.nickname, event.side, event.slot, event.uncertain)
        for event in events
    ] == [
        (None, "Aquamarine", "player2", "active", True),
        (None, "SatoruGojo", "player2", "ally", True),
    ]
    assert all(event.move is None for event in events)


def test_single_opponent_send_out_nickname_is_not_parsed_as_move() -> None:
    events = parse_texts(4374, 874.8, ["Raaf派出了Aquamarine"])

    assert events == []


def test_qa_report_samples_have_no_p1_uncertain_events() -> None:
    parser = LiveSemanticParser()
    samples = [
        *parser.feed(25620, 854.0, ["大嘴鸥使出了", "广域防守！"]),
        *parser.feed(25770, 859.0, ["广域防守的保护！"]),
        *parser.feed(25860, 862.0, ["对手的烈箭鹰使出了", "顺风！"]),
        *parser.feed(25950, 865.0, ["吹起了顺风！"]),
        *parser.feed(35430, 1181.0, ["对手的顺风停止了！"]),
        *parser.feed(61035, 2034.5, ["上吧", "巨钳螳螂", "炽焰咆哮虎", "上吧！目"]),
    ]

    assert not any(event.uncertain for event in samples)
    assert not any(event.actor is None and event.kind == "move_used" for event in samples)


def test_qa_report_raw_lines_replay_without_known_p1_uncertain_events() -> None:
    report_session = (
        Path(__file__).parents[1]
        / "knowledge/reports/live-qa-uncertain-events/data/session.json"
    )
    data = json.loads(report_session.read_text(encoding="utf-8"))
    groups: defaultdict[tuple[int, float], list[str]] = defaultdict(list)
    for line in data["raw_lines"]:
        groups[(line["frame_index"], line["timestamp"])].append(line["text"])

    parser = LiveSemanticParser()
    events = []
    for (frame_index, timestamp), texts in sorted(
        groups.items(),
        key=lambda item: (item[0][1], item[0][0]),
    ):
        events.extend(parser.feed(frame_index, timestamp, texts))

    p1_uncertain = [
        event
        for event in events
        if event.uncertain
        and (event.move in {"广域防守", "顺风"} or (event.effect or "").startswith("上吧"))
    ]
    assert len(events) >= 68
    assert any(event.kind == "switch" for event in events)
    assert p1_uncertain == []


def test_qa_report_turns_do_not_keep_known_p1_actorless_moves() -> None:
    report_session = (
        Path(__file__).parents[1]
        / "knowledge/reports/live-qa-uncertain-events/data/session.json"
    )
    data = json.loads(report_session.read_text(encoding="utf-8"))

    stale_turns = [
        turn
        for turn in data["turns"]
        if turn.get("uncertain")
        and turn.get("actor_pokemon") is None
        and turn.get("move") in {"广域防守", "快速防守", "顺风"}
    ]

    assert stale_turns == []
