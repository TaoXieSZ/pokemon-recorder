"""Scoring harness — compare a BattleRecord against a ground-truth dict.

Step 12.5: the harness function only.  The human-labeled fixture for
``BV12YowBoEnk`` is Wave 3's stub.

Ground-truth ``expected`` dict schema::

    {
        "start_frame": int,
        "end_frame": int,
        "teams": [
            {"label": "player1", "pokemon": ["Pikachu", ...]},
            {"label": "player2", "pokemon": [...]},
        ],
        "turns": [
            {
                "index": int,
                "actor": str,
                "move": str,
                "damage": int,
                "crit": bool,
                "miss": bool,
                "faint": str | None,
            },
            ...
        ],
    }
"""

from __future__ import annotations

from typing import NamedTuple

from pokemon_recorder.domain.models import BattleRecord
from pokemon_recorder.domain.pokedex import normalize_move

__all__ = ["ScoreReport", "score_against_ground_truth"]


class ScoreReport(NamedTuple):
    aggregate: float
    move_match: int
    move_total: int
    damage_match: int
    damage_total: int
    crit_match: int
    crit_total: int
    miss_match: int
    miss_total: int
    faint_match: int
    faint_total: int
    roster_match: int
    roster_total: int
    details: list[str]


def score_against_ground_truth(record: BattleRecord, expected: dict) -> ScoreReport:
    """Score *record* against the ground-truth *expected* dict.

    Returns a :class:`ScoreReport` with per-field match counts and an
    aggregate accuracy in ``[0.0, 1.0]``.  Returns ``aggregate=0.0`` (no
    division-by-zero) when *expected* contains no scoreable fields.
    """
    details: list[str] = []

    move_match = move_total = 0
    damage_match = damage_total = 0
    crit_match = crit_total = 0
    miss_match = miss_total = 0
    faint_match = faint_total = 0
    roster_match = roster_total = 0

    # ------------------------------------------------------------------
    # Turn-level scoring
    # ------------------------------------------------------------------
    expected_turns: list[dict] = expected.get("turns", [])
    predicted_turns = {t.index: t for t in record.turns}

    for exp in expected_turns:
        exp_idx = exp.get("index")
        pred = predicted_turns.get(exp_idx)

        # Secondary alignment by (actor, move) if index lookup fails
        if pred is None:
            for t in record.turns:
                if (
                    t.actor_pokemon == exp.get("actor")
                    and normalize_move(t.move or "")[0] == normalize_move(exp.get("move", ""))[0]
                ):
                    pred = t
                    break

        # Move
        if "move" in exp:
            move_total += 1
            exp_move_norm = normalize_move(exp["move"])[0]
            pred_move_norm = normalize_move(pred.move or "")[0] if pred else ""
            match = exp_move_norm == pred_move_norm
            move_match += int(match)
            pred_move_repr = repr(pred.move) if pred else repr(None)
            ok_str = "OK" if match else "FAIL"
            details.append(
                f"turn[{exp_idx}] move: expected={exp['move']!r} pred={pred_move_repr} {ok_str}"
            )

        # Damage
        if "damage" in exp and exp["damage"] is not None:
            damage_total += 1
            pred_dmg = pred.damage if pred else None
            match = pred_dmg == exp["damage"]
            damage_match += int(match)
            ok_str = "OK" if match else "FAIL"
            details.append(
                f"turn[{exp_idx}] damage: expected={exp['damage']} pred={pred_dmg} {ok_str}"
            )

        # Crit
        if "crit" in exp:
            crit_total += 1
            pred_crit = pred.crit_flag if pred else False
            match = pred_crit == exp["crit"]
            crit_match += int(match)
            ok_str = "OK" if match else "FAIL"
            details.append(
                f"turn[{exp_idx}] crit: expected={exp['crit']} pred={pred_crit} {ok_str}"
            )

        # Miss
        if "miss" in exp:
            miss_total += 1
            pred_miss = pred.miss_flag if pred else False
            match = pred_miss == exp["miss"]
            miss_match += int(match)
            ok_str = "OK" if match else "FAIL"
            details.append(
                f"turn[{exp_idx}] miss: expected={exp['miss']} pred={pred_miss} {ok_str}"
            )

        # Faint
        if "faint" in exp:
            faint_total += 1
            pred_faint = pred.faint_event if pred else None
            match = pred_faint == exp["faint"]
            faint_match += int(match)
            exp_faint_repr = repr(exp["faint"])
            ok_str = "OK" if match else "FAIL"
            details.append(
                f"turn[{exp_idx}] faint: expected={exp_faint_repr} pred={pred_faint!r} {ok_str}"
            )

    # ------------------------------------------------------------------
    # Roster scoring
    # ------------------------------------------------------------------
    expected_teams: list[dict] = expected.get("teams", [])
    predicted_teams = {t.label: {p.name for p in t.pokemon} for t in record.teams}

    for exp_team in expected_teams:
        label = exp_team.get("label")
        exp_names: list[str] = exp_team.get("pokemon", [])
        if not exp_names:
            continue
        pred_names = predicted_teams.get(label, set())
        overlap = len(set(exp_names) & pred_names)
        roster_total += len(exp_names)
        roster_match += overlap
        details.append(
            f"roster[{label}]: expected={exp_names} overlap={overlap}/{len(exp_names)}"
        )

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------
    total_all = (
        move_total + damage_total + crit_total + miss_total + faint_total + roster_total
    )
    match_all = (
        move_match + damage_match + crit_match + miss_match + faint_match + roster_match
    )

    aggregate = (match_all / total_all) if total_all > 0 else 0.0

    return ScoreReport(
        aggregate=aggregate,
        move_match=move_match,
        move_total=move_total,
        damage_match=damage_match,
        damage_total=damage_total,
        crit_match=crit_match,
        crit_total=crit_total,
        miss_match=miss_match,
        miss_total=miss_total,
        faint_match=faint_match,
        faint_total=faint_total,
        roster_match=roster_match,
        roster_total=roster_total,
        details=details,
    )
