"""Best-effort semantic parser for Chinese live OCR transcript lines."""

from __future__ import annotations

import re
from collections import deque

from pokemon_recorder.domain.pokedex import normalize_move, normalize_pokemon
from pokemon_recorder.live.events import LiveSemanticEvent, LiveSide, LiveSlot

_DAMAGE_RE = re.compile(r"造成\s*(\d+)\s*伤害")
_COMBINED_MOVE_RE = re.compile(r"^(.+?)使出了(.+)$")
_MOVE_USED_SUFFIX = "使出了"
_PUNCT = " !！。.,，"
_BUFFER_SECONDS = 4.0
_SEMANTIC_DEDUPE_SECONDS = 5.0
_MOVE_NAME_SCORE_THRESHOLD = 0.75
_NAME_SPLIT_RE = re.compile(r"[!！。.,，、\s]+")
_NON_MOVE_MARKERS = (
    "上吧",
    "回来",
    "倒下",
    "没有击中",
    "吹起了",
    "停止了",
    "的保护",
    "摆出了",
    "防守的架势",
    "变得万众瞩目",
    "守护住",
    "喝光了",
    "泡的茶",
)
_EFFECT_MARKERS = (
    "吸收了",
    "无法使出",
    "效果",
    "命中要害",
    *_NON_MOVE_MARKERS,
)
_PLAYER_SEND_OUT_MARKERS = ("上吧",)
_OPPONENT_SEND_OUT_MARKERS = ("派出了",)
_SEND_OUT_MARKERS = (*_PLAYER_SEND_OUT_MARKERS, *_OPPONENT_SEND_OUT_MARKERS)
_DOUBLES_SLOTS: tuple[LiveSlot, ...] = ("active", "ally")


class LiveSemanticParser:
    """Incrementally parse raw OCR text groups into semantic events."""

    def __init__(self) -> None:
        self._pending_actor: tuple[str, int, float, list[str]] | None = None
        self._last_move: LiveSemanticEvent | None = None
        self._recent: deque[LiveSemanticEvent] = deque(maxlen=100)

    def reset(self) -> None:
        self._pending_actor = None
        self._last_move = None
        self._recent.clear()

    def feed(self, frame_index: int, timestamp: float, texts: list[str]) -> list[LiveSemanticEvent]:
        events: list[LiveSemanticEvent] = []
        cleaned = [_clean_text(text) for text in texts if _clean_text(text)]
        if not cleaned:
            return events

        joined = "".join(cleaned)
        switch_events = _parse_switch_events(frame_index, timestamp, cleaned, joined)
        events.extend(switch_events)
        for text in cleaned:
            if _is_opponent_switch_text_fragment(text) or (
                switch_events and _is_player_switch_text_fragment(text)
            ):
                continue
            damage_stripped = _DAMAGE_RE.sub("", text).strip(_PUNCT)
            combined = _COMBINED_MOVE_RE.match(damage_stripped)
            if combined is not None:
                actor_raw, move_text = combined.groups()
                if actor_raw.strip() and move_text.strip():
                    actor = _normalize_actor(actor_raw)
                    event = self._build_move_event(frame_index, timestamp, move_text, actor=actor)
                    events.append(event)
                    self._last_move = event
                    continue

            if _DAMAGE_RE.search(text):
                continue
            if text.endswith(_MOVE_USED_SUFFIX):
                actor_raw = text[: -len(_MOVE_USED_SUFFIX)].strip()
                actor = _normalize_actor(actor_raw)
                self._pending_actor = (actor, frame_index, timestamp, [text])
                continue

            event = self._parse_effect(frame_index, timestamp, text, cleaned)
            if event is not None:
                events.append(event)
                continue

            if _looks_like_move_name(text):
                event = self._build_move_event(frame_index, timestamp, text)
                if _is_recent_duplicate_move(event, self._last_move):
                    continue
                events.append(event)
                self._last_move = event
                continue

        damage_match = _DAMAGE_RE.search(joined)
        if damage_match:
            damage = int(damage_match.group(1))
            event = self._attach_damage(frame_index, timestamp, cleaned, damage)
            events.append(event)

        deduped = self._dedupe(events)
        self._recent.extend(deduped)
        return [event for event in deduped if event.kind != "raw"]

    def _build_move_event(
        self,
        frame_index: int,
        timestamp: float,
        move_text: str,
        *,
        actor: str | None = None,
    ) -> LiveSemanticEvent:
        raw_text = [move_text]
        uncertain = False
        if actor is not None:
            self._pending_actor = None
        elif self._pending_actor is not None:
            pending_actor, _pending_frame, pending_ts, pending_raw = self._pending_actor
            if timestamp - pending_ts <= _BUFFER_SECONDS:
                actor = pending_actor
                raw_text = [*pending_raw, move_text]
            else:
                uncertain = True
            self._pending_actor = None
        else:
            uncertain = True

        move = _normalize_move(move_text)
        return LiveSemanticEvent(
            kind="move_used",
            frame_index=frame_index,
            timestamp=timestamp,
            raw_text=raw_text,
            actor=actor,
            move=move,
            uncertain=uncertain or actor is None,
        )

    def _attach_damage(
        self,
        frame_index: int,
        timestamp: float,
        raw_text: list[str],
        damage: int,
    ) -> LiveSemanticEvent:
        if self._last_move is not None and timestamp - self._last_move.timestamp <= _BUFFER_SECONDS:
            self._last_move.damage = damage
            self._last_move.raw_text = _merge_raw(self._last_move.raw_text, raw_text)
            return LiveSemanticEvent(
                kind="damage",
                frame_index=frame_index,
                timestamp=timestamp,
                raw_text=raw_text,
                actor=self._last_move.actor,
                move=self._last_move.move,
                target=self._last_move.target,
                damage=damage,
                uncertain=self._last_move.uncertain,
            )
        return LiveSemanticEvent(
            kind="damage",
            frame_index=frame_index,
            timestamp=timestamp,
            raw_text=raw_text,
            damage=damage,
            uncertain=True,
        )

    def _parse_effect(
        self,
        frame_index: int,
        timestamp: float,
        text: str,
        group: list[str],
    ) -> LiveSemanticEvent | None:
        if "畏缩" in text:
            actor = _actor_from_group(group, text)
            return LiveSemanticEvent(
                kind="flinch",
                frame_index=frame_index,
                timestamp=timestamp,
                raw_text=group,
                actor=actor,
                effect=text,
                uncertain=actor is None,
            )
        if "超级进化" in text:
            return LiveSemanticEvent(
                kind="mega",
                frame_index=frame_index,
                timestamp=timestamp,
                raw_text=group,
                effect=text,
            )
        if _is_bare_switch_fragment(text, group):
            return None
        if "提高" in text or "降低" in text:
            actor = _actor_from_group(group, text)
            return LiveSemanticEvent(
                kind="stat_change",
                frame_index=frame_index,
                timestamp=timestamp,
                raw_text=group,
                actor=actor,
                effect=text,
                uncertain=actor is None,
            )
        if any(keyword in text for keyword in _EFFECT_MARKERS):
            actor = _actor_from_group(group, text)
            if actor is None:
                actor = _actor_from_effect_text(text)
            target = _target_from_effect_text(text)
            return LiveSemanticEvent(
                kind="effect",
                frame_index=frame_index,
                timestamp=timestamp,
                raw_text=group,
                actor=actor,
                target=target,
                effect=text,
                uncertain=actor is None and not _is_side_condition_effect(text),
            )
        return None

    def _dedupe(self, events: list[LiveSemanticEvent]) -> list[LiveSemanticEvent]:
        emitted: list[LiveSemanticEvent] = []
        for event in events:
            key = _dedupe_key(event)
            if (
                event.uncertain
                and event.actor is None
                and event.kind not in {"move_used", "damage"}
                and any(
                    _same_actorless_effect(recent, event)
                    and event.timestamp - recent.timestamp <= _SEMANTIC_DEDUPE_SECONDS
                    for recent in self._recent
                )
            ):
                continue
            if any(
                _dedupe_key(recent) == key
                and event.timestamp - recent.timestamp <= _SEMANTIC_DEDUPE_SECONDS
                for recent in self._recent
            ):
                continue
            if any(
                _dedupe_key(recent) == key
                and event.timestamp - recent.timestamp <= _SEMANTIC_DEDUPE_SECONDS
                for recent in emitted
            ):
                continue
            emitted.append(event)
        return emitted


def parse_texts(frame_index: int, timestamp: float, texts: list[str]) -> list[LiveSemanticEvent]:
    parser = LiveSemanticParser()
    return parser.feed(frame_index, timestamp, texts)


def _parse_switch_events(
    frame_index: int,
    timestamp: float,
    group: list[str],
    joined: str,
) -> list[LiveSemanticEvent]:
    side = _switch_side(group, joined)
    if side is None:
        return []
    names = _pokemon_names_from_group(group)
    if len(names) >= len(_DOUBLES_SLOTS):
        return [
            LiveSemanticEvent(
                kind="switch",
                frame_index=frame_index,
                timestamp=timestamp,
                raw_text=group,
                actor=name,
                side=side,
                slot=slot,
                effect="send_out",
            )
            for slot, name in zip(_DOUBLES_SLOTS, names, strict=False)
        ]
    if side != "player2":
        return []
    nicknames = _opponent_nicknames_from_group(group)
    if len(nicknames) < len(_DOUBLES_SLOTS):
        return []
    return [
        LiveSemanticEvent(
            kind="switch",
            frame_index=frame_index,
            timestamp=timestamp,
            raw_text=group,
            nickname=nickname,
            side=side,
            slot=slot,
            effect="send_out",
            uncertain=True,
        )
        for slot, nickname in zip(_DOUBLES_SLOTS, nicknames, strict=False)
    ]


def _switch_side(group: list[str], joined: str) -> LiveSide | None:
    if any(marker in joined for marker in _PLAYER_SEND_OUT_MARKERS):
        return "player1"
    if any(marker in joined for marker in _OPPONENT_SEND_OUT_MARKERS):
        return "player2"
    return None


def _pokemon_names_from_group(group: list[str]) -> list[str]:
    names: list[str] = []
    for text in group:
        raw_text = text
        for marker in _SEND_OUT_MARKERS:
            raw_text = raw_text.replace(marker, " ")
        raw_text = raw_text.replace("和", " ")
        for raw in _NAME_SPLIT_RE.split(raw_text):
            raw = raw.removesuffix("的").strip(_PUNCT)
            if not raw:
                continue
            pokemon, score = normalize_pokemon(raw)
            if score < 0.9 or pokemon in names:
                continue
            names.append(pokemon)
    return names[:2]


def _opponent_nicknames_from_group(group: list[str]) -> list[str]:
    nicknames: list[str] = []
    for text in group:
        raw_text = text
        if "派出了" in raw_text:
            raw_text = raw_text.split("派出了", 1)[1]
        raw_text = raw_text.removeprefix("和").strip(_PUNCT)
        if not raw_text:
            continue
        for raw in _NAME_SPLIT_RE.split(raw_text):
            nickname = raw.removeprefix("和").strip(_PUNCT)
            if not _looks_like_nickname(nickname) or nickname in nicknames:
                continue
            nicknames.append(nickname)
    return nicknames[:2]


def _looks_like_nickname(text: str) -> bool:
    if len(text) < 2 or text.isdigit():
        return False
    if any(marker in text for marker in _SEND_OUT_MARKERS):
        return False
    pokemon, score = normalize_pokemon(text)
    return score < 0.9 or pokemon != text


def _is_opponent_switch_text_fragment(text: str) -> bool:
    return any(marker in text for marker in _OPPONENT_SEND_OUT_MARKERS) or text.startswith("和")


def _is_player_switch_text_fragment(text: str) -> bool:
    return any(marker in text for marker in _PLAYER_SEND_OUT_MARKERS)


def _clean_text(text: str) -> str:
    return text.strip().strip(_PUNCT)


def _looks_like_move_name(text: str) -> bool:
    if text.endswith(_MOVE_USED_SUFFIX):
        return False
    if _is_repeated_char_noise(text):
        return False
    if any(
        marker in text
        for marker in ("造成", "畏缩", "提高", "降低", *_EFFECT_MARKERS, *_NON_MOVE_MARKERS)
    ):
        return False
    _pokemon, pokemon_score = normalize_pokemon(text.removesuffix("的"))
    if pokemon_score >= 0.9:
        return False
    move, score = normalize_move(text)
    return score >= _MOVE_NAME_SCORE_THRESHOLD


def _is_repeated_char_noise(text: str) -> bool:
    compact = text.strip(_PUNCT)
    return len(compact) >= 3 and len(set(compact)) == 1


def _normalize_actor(text: str) -> str:
    raw = text.removeprefix("对手的").removesuffix("的").strip()
    pokemon, score = normalize_pokemon(raw)
    return pokemon if score >= 0.6 else raw


def _actor_from_group(group: list[str], current_text: str) -> str | None:
    if not group or group[0] == current_text:
        return None
    raw = group[0].removeprefix("对手的").removesuffix("的").strip()
    pokemon, score = normalize_pokemon(raw)
    return pokemon if score >= 0.6 else None


def _actor_from_effect_text(text: str) -> str | None:
    for marker in ("倒下", "喝光了", "摆出了", "变得万众瞩目", "守护住", "回来"):
        if marker not in text:
            continue
        raw = text.split(marker, 1)[0]
        raw = raw.removeprefix("对手的").removesuffix("的").strip(_PUNCT)
        if not raw:
            continue
        pokemon, score = normalize_pokemon(raw)
        return pokemon if score >= 0.6 else raw
    if text.startswith("上吧"):
        raw = text.removeprefix("上吧").strip(_PUNCT)
        if len(raw) <= 1:
            return None
        pokemon, score = normalize_pokemon(raw)
        return pokemon if score >= 0.6 else raw or None
    return None


def _is_bare_switch_fragment(text: str, group: list[str]) -> bool:
    if text == "上吧":
        return True
    if not text.startswith("上吧"):
        return False
    raw = text.removeprefix("上吧").strip(_PUNCT)
    if len(raw) > 1:
        return False
    return any(_is_exact_pokemon_name(item) for item in group if item != text)


def _is_side_condition_effect(text: str) -> bool:
    return "的保护" in text or "吹起了顺风" in text or "顺风停止了" in text


def _is_exact_pokemon_name(text: str) -> bool:
    raw = text.removeprefix("对手的").removesuffix("的").strip(_PUNCT)
    if not raw:
        return False
    _pokemon, score = normalize_pokemon(raw)
    return score >= 0.9


def _target_from_effect_text(text: str) -> str | None:
    if "没有击中" not in text:
        return None
    raw = text.split("没有击中", 1)[1].strip(_PUNCT)
    pokemon, score = normalize_pokemon(raw)
    return pokemon if score >= 0.6 else raw or None


def _normalize_move(text: str) -> str:
    raw = text.strip().strip(_PUNCT)
    move, score = normalize_move(raw)
    return move if score >= 0.6 else raw


def _merge_raw(left: list[str], right: list[str]) -> list[str]:
    merged = list(left)
    for text in right:
        if text not in merged:
            merged.append(text)
    return merged


def _is_recent_duplicate_move(
    event: LiveSemanticEvent,
    last_move: LiveSemanticEvent | None,
) -> bool:
    return (
        event.actor is None
        and last_move is not None
        and event.move == last_move.move
        and event.timestamp - last_move.timestamp <= _BUFFER_SECONDS
    )


def _dedupe_key(event: LiveSemanticEvent) -> tuple[object, ...]:
    if event.kind == "move_used":
        return (event.kind, event.actor, event.move, event.target)
    if event.kind == "damage":
        return (event.kind, event.actor, event.move, event.target, event.damage)
    if event.kind == "switch":
        return (event.kind, event.side, event.slot, event.actor, event.nickname, event.effect)
    return (event.kind, event.actor, event.target, event.effect)


def _same_actorless_effect(recent: LiveSemanticEvent, event: LiveSemanticEvent) -> bool:
    return (
        recent.kind == event.kind
        and recent.effect == event.effect
        and recent.target == event.target
        and recent.actor is not None
    )
