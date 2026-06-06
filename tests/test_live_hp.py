from __future__ import annotations

from pokemon_recorder.live.hp import (
    crop_live_hp_slot,
    estimate_hp_observation_from_bar,
    parse_hp_observation,
    parse_hp_pokemon_name,
)
from pokemon_recorder.pipeline.ocr import OcrToken


def _tok(text: str, conf: float = 0.9) -> OcrToken:
    return OcrToken(text=text, confidence=conf, bbox=(0, 0, 20, 10))


def test_parse_exact_hp_value() -> None:
    observation = parse_hp_observation(
        frame_index=10,
        timestamp=1.0,
        side="player1",
        slot="active",
        tokens=[_tok("大嘴鸥"), _tok("167/167")],
    )

    assert observation is not None
    assert observation.pokemon == "大嘴鸥"
    assert observation.current_hp == 167
    assert observation.max_hp == 167
    assert observation.percent == 100


def test_parse_exact_low_hp_value() -> None:
    observation = parse_hp_observation(
        frame_index=10,
        timestamp=1.0,
        side="player1",
        slot="ally",
        tokens=[_tok("铝钢桥龙"), _tok("9/197")],
    )

    assert observation is not None
    assert observation.current_hp == 9
    assert observation.max_hp == 197
    assert observation.percent == 5


def test_parse_hp_percent() -> None:
    observation = parse_hp_observation(
        frame_index=10,
        timestamp=1.0,
        side="player2",
        slot="ally",
        tokens=[_tok("袋兽"), _tok("29%")],
    )

    assert observation is not None
    assert observation.pokemon == "袋兽"
    assert observation.current_hp is None
    assert observation.max_hp is None
    assert observation.percent == 29


def test_parse_hp_ignores_timer_noise() -> None:
    observation = parse_hp_observation(
        frame_index=10,
        timestamp=1.0,
        side="player1",
        slot="active",
        tokens=[_tok("06:47"), _tok("4/5"), _tok("111/197")],
    )

    assert observation is not None
    assert observation.current_hp == 111
    assert observation.max_hp == 197
    assert observation.raw_text == ["111/197"]


def test_parse_hp_pokemon_name_without_hp_value() -> None:
    name = parse_hp_pokemon_name([
        _tok("06:47"),
        _tok("袋兽"),
        _tok("COMMAND"),
    ])

    assert name == "袋兽"


def test_parse_hp_pokemon_name_ignores_low_confidence_guess() -> None:
    name = parse_hp_pokemon_name([_tok("袋兽", conf=0.40)])

    assert name is None


def test_estimate_hp_observation_from_colored_bar() -> None:
    import numpy as np

    crop = np.zeros((40, 200, 3), dtype=np.uint8)
    crop[24:28, 60:177] = (0, 255, 0)

    observation = estimate_hp_observation_from_bar(
        frame_index=10,
        timestamp=1.0,
        side="player2",
        slot="active",
        crop=crop,
    )

    assert observation is not None
    assert observation.percent == 100
    assert observation.current_hp is None
    assert observation.raw_text == ["hp-bar-estimate:117/117"]


def test_estimate_hp_observation_from_partial_yellow_bar() -> None:
    import numpy as np

    crop = np.zeros((40, 200, 3), dtype=np.uint8)
    crop[24:28, 60:118] = (0, 220, 255)

    observation = estimate_hp_observation_from_bar(
        frame_index=10,
        timestamp=1.0,
        side="player2",
        slot="ally",
        crop=crop,
    )

    assert observation is not None
    assert observation.percent == 50
    assert observation.confidence == 0.58


def test_estimate_hp_observation_from_bar_preserves_pokemon_name() -> None:
    import numpy as np

    crop = np.zeros((40, 200, 3), dtype=np.uint8)
    crop[24:28, 60:118] = (0, 220, 255)

    observation = estimate_hp_observation_from_bar(
        frame_index=10,
        timestamp=1.0,
        side="player2",
        slot="ally",
        crop=crop,
        pokemon="袋兽",
    )

    assert observation is not None
    assert observation.pokemon == "袋兽"
    assert observation.raw_text == ["袋兽", "hp-bar-estimate:58/117"]


def test_estimate_hp_observation_uses_player1_bar_width() -> None:
    import numpy as np

    crop = np.zeros((40, 200, 3), dtype=np.uint8)
    crop[24:28, 60:115] = (0, 220, 255)

    observation = estimate_hp_observation_from_bar(
        frame_index=10,
        timestamp=1.0,
        side="player1",
        slot="active",
        crop=crop,
    )

    assert observation is not None
    assert observation.percent == 50


def test_estimate_hp_observation_ignores_non_bar_colored_ui() -> None:
    import numpy as np

    crop = np.zeros((80, 200, 3), dtype=np.uint8)
    crop[4:16, 20:180] = (0, 255, 0)
    crop[60:70, 30:45] = (0, 255, 0)

    observation = estimate_hp_observation_from_bar(
        frame_index=10,
        timestamp=1.0,
        side="player2",
        slot="active",
        crop=crop,
    )

    assert observation is None


def test_estimate_hp_observation_ignores_in_band_wrong_position_run() -> None:
    import numpy as np

    crop = np.zeros((80, 200, 3), dtype=np.uint8)
    crop[48:54, 0:80] = (0, 255, 0)

    observation = estimate_hp_observation_from_bar(
        frame_index=10,
        timestamp=1.0,
        side="player2",
        slot="active",
        crop=crop,
    )

    assert observation is None


def test_crop_live_hp_slot_splits_combined_region_horizontally(monkeypatch) -> None:
    import numpy as np
    from pokemon_recorder.live import hp as mod

    combined = np.zeros((10, 20, 3), dtype=np.uint8)
    combined[:, :10] = (1, 2, 3)
    combined[:, 10:] = (4, 5, 6)
    monkeypatch.setattr(mod, "crop_combined_hp", lambda frame, side: combined)

    frame = np.zeros((20, 20, 3), dtype=np.uint8)

    active = crop_live_hp_slot(frame, "player1", "active")
    ally = crop_live_hp_slot(frame, "player1", "ally")

    assert active.shape == (10, 10, 3)
    assert ally.shape == (10, 10, 3)
    assert active[0, 0].tolist() == [1, 2, 3]
    assert ally[0, 0].tolist() == [4, 5, 6]
