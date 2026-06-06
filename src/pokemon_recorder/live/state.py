"""Observed live battle state reducer."""

from __future__ import annotations

from collections import deque

from pokemon_recorder.live.events import (
    LiveBattleStateSnapshot,
    LiveDamageLink,
    LiveHpChange,
    LiveHpObservation,
    LivePokemonSlotState,
    LiveSemanticEvent,
)

_DROP_TOLERANCE = 1
_DAMAGE_LINK_WINDOW_SECONDS = 5.0
_LOW_CONFIDENCE_PERCENT_CHANGE = 8
_HIGH_CONFIDENCE_PERCENT_CHANGE = 5
_HIGH_CONFIDENCE_FLOOR = 0.8


class LiveBattleStateReducer:
    """Reduce live HP observations and semantic damage into conservative state."""

    def __init__(self) -> None:
        self._slots: dict[tuple[str, str], LivePokemonSlotState] = {}
        self._hp_baselines: dict[tuple[str, str], LivePokemonSlotState] = {}
        self._nickname_slots: dict[tuple[str, str], tuple[str, str]] = {}
        self._pending_damage: deque[LiveDamageLink] = deque(maxlen=20)
        self._damage_links: deque[LiveDamageLink] = deque(maxlen=50)

    def reset(self) -> None:
        self._slots.clear()
        self._hp_baselines.clear()
        self._nickname_slots.clear()
        self._pending_damage.clear()
        self._damage_links.clear()

    def add_semantic_event(self, payload: dict) -> LiveDamageLink | None:
        event = LiveSemanticEvent.model_validate(payload)
        if event.kind == "switch":
            self._remember_slot_name(event)
            return None
        if event.kind != "damage" or event.damage is None:
            return None
        link = LiveDamageLink(
            frame_index=event.frame_index,
            timestamp=event.timestamp,
            damage=event.damage,
            actor=event.actor,
            move=event.move,
            status="unresolved",
            ko_hint="unknown",
            raw_text=event.raw_text,
        )
        self._pending_damage.append(link)
        self._damage_links.append(link)
        return link

    def _remember_slot_name(self, event: LiveSemanticEvent) -> None:
        if (event.actor is None and event.nickname is None) or event.side is None or event.slot is None:
            return
        key = (event.side, event.slot)
        previous = self._slots.get(key)
        state = LivePokemonSlotState(
            side=event.side,
            slot=event.slot,
            pokemon=event.actor,
            nickname=event.nickname,
            current_hp=None,
            max_hp=None,
            percent=None,
            last_damage=None,
            last_observed_frame=event.frame_index,
            last_observed_timestamp=event.timestamp,
            confidence=previous.confidence if previous else event.confidence,
        )
        self._slots[key] = state
        self._hp_baselines.pop(key, None)
        if event.nickname:
            self._nickname_slots[(event.side, event.nickname)] = key

    def add_hp_observation(self, payload: dict) -> LiveBattleStateSnapshot:
        return self.add_hp_observations([payload])

    def add_hp_observations(
        self,
        observations: list[LiveHpObservation | dict],
    ) -> LiveBattleStateSnapshot:
        observations = [LiveHpObservation.model_validate(observation) for observation in observations]
        candidates = self._drop_candidates(observations)
        resolved_damage = self._resolve_pending_damage(candidates)
        hp_changes = self._hp_changes(observations)
        for observation in observations:
            self._slots[(observation.side, observation.slot)] = _state_from_observation(
                observation,
                self._slots.get((observation.side, observation.slot)),
                resolved_damage.get((observation.side, observation.slot)),
            )
        frame_index = observations[-1].frame_index if observations else 0
        timestamp = observations[-1].timestamp if observations else 0.0
        return self.snapshot(frame_index, timestamp, hp_changes=hp_changes)

    def snapshot(
        self,
        frame_index: int,
        timestamp: float,
        *,
        hp_changes: list[LiveHpChange] | None = None,
    ) -> LiveBattleStateSnapshot:
        return LiveBattleStateSnapshot(
            frame_index=frame_index,
            timestamp=timestamp,
            slots=sorted(self._slots.values(), key=lambda state: (state.side, state.slot)),
            hp_changes=hp_changes or [],
            damage_links=list(self._damage_links)[-10:],
        )

    def _drop_candidates(
        self,
        observations: list[LiveHpObservation],
    ) -> list[tuple[LiveHpObservation, int, str]]:
        candidates: list[tuple[LiveHpObservation, int, str]] = []
        for observation in observations:
            previous = self._slots.get((observation.side, observation.slot))
            if previous is None:
                continue
            if observation.current_hp is not None and previous.current_hp is not None:
                drop = previous.current_hp - observation.current_hp
                if drop > 0:
                    candidates.append((observation, drop, "exact"))
                    continue
            if observation.percent is not None and previous.percent is not None:
                drop = previous.percent - observation.percent
                if drop > 0:
                    candidates.append((observation, drop, "percent"))
        return candidates

    def _hp_changes(self, observations: list[LiveHpObservation]) -> list[LiveHpChange]:
        changes: list[LiveHpChange] = []
        for observation in observations:
            key = (observation.side, observation.slot)
            baseline = self._hp_baselines.get(key)
            if baseline is None:
                current_state = _state_from_observation(observation, self._slots.get(key))
                self._hp_baselines[key] = current_state
                continue
            change = _hp_change_from_observation(observation, baseline)
            if change is not None:
                changes.append(change)
                self._hp_baselines[key] = _state_from_observation(observation, baseline)
        return changes

    def _resolve_pending_damage(
        self,
        candidates: list[tuple[LiveHpObservation, int, str]],
    ) -> dict[tuple[str, str], int]:
        resolved_damage: dict[tuple[str, str], int] = {}
        for link in list(self._pending_damage):
            matches = [
                (observation, mode)
                for observation, drop, mode in candidates
                if abs(drop - link.damage) <= _DROP_TOLERANCE
                and 0 <= observation.timestamp - link.timestamp <= _DAMAGE_LINK_WINDOW_SECONDS
            ]
            if len(matches) == 1:
                observation, mode = matches[0]
                link.status = "resolved"
                link.target_side = observation.side
                link.target_slot = observation.slot
                link.target_name = observation.pokemon
                link.ko_hint = _ko_hint(observation, link.damage, mode)
                resolved_damage[(observation.side, observation.slot)] = link.damage
                self._pending_damage.remove(link)
            elif len(matches) > 1:
                link.status = "ambiguous"
                link.ko_hint = "ambiguous target"
                self._pending_damage.remove(link)
            elif candidates and candidates[-1][0].timestamp - link.timestamp > _DAMAGE_LINK_WINDOW_SECONDS:
                self._pending_damage.remove(link)
        return resolved_damage


def _state_from_observation(
    observation: LiveHpObservation,
    previous: LivePokemonSlotState | None,
    resolved_damage: int | None = None,
) -> LivePokemonSlotState:
    return LivePokemonSlotState(
        side=observation.side,
        slot=observation.slot,
        pokemon=observation.pokemon or (previous.pokemon if previous else None),
        nickname=observation.nickname or (previous.nickname if previous else None),
        current_hp=observation.current_hp,
        max_hp=observation.max_hp,
        percent=observation.percent if observation.percent is not None else (
            previous.percent if previous else None
        ),
        last_damage=resolved_damage if resolved_damage is not None else (
            previous.last_damage if previous else None
        ),
        last_observed_frame=observation.frame_index,
        last_observed_timestamp=observation.timestamp,
        confidence=observation.confidence,
    )


def _hp_change_from_observation(
    observation: LiveHpObservation,
    previous: LivePokemonSlotState,
) -> LiveHpChange | None:
    if observation.current_hp is not None and previous.current_hp is not None:
        delta = observation.current_hp - previous.current_hp
        if delta == 0:
            return None
        return LiveHpChange(
            frame_index=observation.frame_index,
            timestamp=observation.timestamp,
            side=observation.side,
            slot=observation.slot,
            pokemon=observation.pokemon or previous.pokemon,
            nickname=observation.nickname or previous.nickname,
            previous_current_hp=previous.current_hp,
            current_hp=observation.current_hp,
            previous_percent=previous.percent,
            percent=observation.percent,
            delta=delta,
            mode="exact",
            confidence=observation.confidence,
            raw_text=observation.raw_text,
        )

    if observation.percent is None or previous.percent is None:
        return None
    delta = observation.percent - previous.percent
    threshold = (
        _HIGH_CONFIDENCE_PERCENT_CHANGE
        if observation.confidence >= _HIGH_CONFIDENCE_FLOOR and previous.confidence >= _HIGH_CONFIDENCE_FLOOR
        else _LOW_CONFIDENCE_PERCENT_CHANGE
    )
    if abs(delta) < threshold:
        return None
    return LiveHpChange(
        frame_index=observation.frame_index,
        timestamp=observation.timestamp,
        side=observation.side,
        slot=observation.slot,
        pokemon=observation.pokemon or previous.pokemon,
        nickname=observation.nickname or previous.nickname,
        previous_percent=previous.percent,
        percent=observation.percent,
        delta=delta,
        mode="percent",
        confidence=min(observation.confidence, previous.confidence),
        raw_text=observation.raw_text,
    )


def _ko_hint(observation: LiveHpObservation, damage: int, mode: str) -> str:
    if mode == "exact" and observation.current_hp is not None:
        return "KO likely" if damage >= observation.current_hp else f"needs {observation.current_hp}"
    if mode == "percent" and observation.percent is not None:
        return "percentage-only"
    return "unknown"
