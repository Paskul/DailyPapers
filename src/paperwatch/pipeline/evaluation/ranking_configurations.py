"""Which rankers the benchmark compares, read from the ranker's own lists when the benchmark runs.

Nothing here names a signal, a fusion mode or a normalization:

    signals          paperwatch.core.ranking_signals.RANKING_SIGNALS, each with the `[screening]` setting that holds
                     its weight (paperwatch.config.sections.screening.WEIGHT_SETTING_BY_SIGNAL)
    fusion modes     paperwatch.core.ranking_signals.FUSION_MODES
    normalizations   paperwatch.core.ranking_signals.SIGNAL_NORMALIZATIONS

The configurations, in this order:

    configured                 the ranker exactly as the settings configure it (the headline row)
    fusion:<mode>              every fusion mode, with diversity off
    fusion:<mode>+diversity    every fusion mode, with diversity on (the configured level, or DIVERSITY_PROBE when
                               the settings turn it off), which reorders the top of the list
    normalization:<name>       the configured ranker with each signal normalization (SIGNAL_NORMALIZATIONS) that
                               is not the configured one
    only:<signal>              each signal alone (its weight 1, the others 0), diversity off: the signal's own order
    without:<signal>           the configured ranker without one signal (its weight 0), for each signal in use; it
                               keeps the configured fusion and diversity, so it compares with the `configured` row
    triage:oracle              (only when asked for) the configured ranker followed by abstract triage with a
                               perfect rater: the first ORACLE_TRIAGE_SHORTLIST places are reordered by the case's
                               own grades as ratings (rating first, the fused order within a rating), papers graded
                               below ORACLE_TRIAGE_MINIMUM_RATING move behind them; the ceiling triage can reach
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from paperwatch.config import ScreeningSettings
from paperwatch.config.sections.screening import WEIGHT_SETTING_BY_SIGNAL
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.ranking_signals import FUSION_MODES, RANKING_SIGNALS, SIGNAL_NORMALIZATIONS

CONFIGURED_RANKER_NAME = "configured"
FUSION_SETTING = "fusion"
DIVERSITY_SETTING = "diversity"
NORMALIZATION_SETTING = "normalization"
DIVERSITY_PROBE = 0.3  # the diversity the "+diversity" rows use when the settings turn diversity off
ORACLE_TRIAGE_NAME = "triage:oracle"
ORACLE_TRIAGE_SHORTLIST = 90  # the short list of a topic with the default 30 daily slots (3 x 30)
ORACLE_TRIAGE_MINIMUM_RATING = 2  # [screening.triage] minimum_rating's default


class ConfigurationKind(StrEnum):
    FULL_RANKER = "full_ranker"
    SINGLE_SIGNAL = "single_signal"
    WITHOUT_SIGNAL = "without_signal"
    ORACLE_TRIAGE = "oracle_triage"


@dataclass(frozen=True)
class RankingConfiguration:
    name: str  # short and stable: it keys the stored results ("configured", "fusion:<mode>", "only:<signal>", ...)
    description: str
    kind: ConfigurationKind
    setting_overrides: Mapping[str, object] = field(default_factory=dict)

    def apply_to(self, screening_settings: ScreeningSettings) -> ScreeningSettings:
        return replace(screening_settings, **self.setting_overrides)  # type: ignore[arg-type]


def signal_weight_settings() -> dict[str, str]:
    """{signal name: the screening setting that holds its weight}, in the ranker's signal order."""
    return {signal.value: WEIGHT_SETTING_BY_SIGNAL[signal] for signal in RANKING_SIGNALS}


def offered_fusion_modes() -> tuple[str, ...]:
    return tuple(mode.value for mode in FUSION_MODES)


def oracle_triage_order(order: Sequence[str], grades: Mapping[str, float]) -> list[str]:
    """`order` after abstract triage by a rater whose ratings are `grades` (module docstring, triage:oracle)."""
    shortlist = list(order[:ORACLE_TRIAGE_SHORTLIST])
    position = {paper_id: index for index, paper_id in enumerate(shortlist)}
    kept = [paper_id for paper_id in shortlist if grades.get(paper_id, 0) >= ORACLE_TRIAGE_MINIMUM_RATING]
    kept.sort(key=lambda paper_id: (-grades.get(paper_id, 0), position[paper_id]))
    return (
        kept + [paper_id for paper_id in shortlist if paper_id not in set(kept)] + list(order[ORACLE_TRIAGE_SHORTLIST:])
    )


def build_ranking_configurations(
    screening_settings: ScreeningSettings, fusion_modes: Sequence[str] = (), *, oracle_triage: bool = False
) -> tuple[RankingConfiguration, ...]:
    """Every configuration to measure (module docstring). `fusion_modes` limits the fusion rows (default: every mode
    on offer). Raises ConfigurationError for a mode the ranker does not offer."""
    offered_modes = offered_fusion_modes()
    unknown_modes = [mode for mode in fusion_modes if mode not in offered_modes]
    if unknown_modes:
        raise ConfigurationError(
            f"unknown fusion mode {unknown_modes[0]!r}",
            operator_hint=f"the ranker offers: {', '.join(offered_modes)}",
        )
    selected_modes = tuple(dict.fromkeys(fusion_modes)) or offered_modes
    diversity_on = screening_settings.diversity if screening_settings.diversity > 0 else DIVERSITY_PROBE

    configurations = [
        RankingConfiguration(
            CONFIGURED_RANKER_NAME,
            f"the ranker as configured ({screening_settings.fusion}, diversity {screening_settings.diversity:g})",
            ConfigurationKind.FULL_RANKER,
        )
    ]
    for mode in selected_modes:
        configurations.append(
            RankingConfiguration(
                f"fusion:{mode}",
                f"every signal, fused by {mode}, diversity off",
                ConfigurationKind.FULL_RANKER,
                {FUSION_SETTING: mode, DIVERSITY_SETTING: 0.0},
            )
        )
        configurations.append(
            RankingConfiguration(
                f"fusion:{mode}+diversity",
                f"every signal, fused by {mode}, diversity {diversity_on:g}",
                ConfigurationKind.FULL_RANKER,
                {FUSION_SETTING: mode, DIVERSITY_SETTING: diversity_on},
            )
        )
    for normalization in SIGNAL_NORMALIZATIONS:
        if normalization.value != screening_settings.normalization:
            configurations.append(
                RankingConfiguration(
                    f"normalization:{normalization.value}",
                    f"the configured ranker with {normalization.value} normalization",
                    ConfigurationKind.FULL_RANKER,
                    {NORMALIZATION_SETTING: normalization.value},
                )
            )
    weight_settings = signal_weight_settings()
    for signal_name, weight_setting in weight_settings.items():
        overrides: dict[str, object] = {other: 0.0 for other in weight_settings.values()}
        overrides[weight_setting] = 1.0
        overrides[DIVERSITY_SETTING] = 0.0
        configurations.append(
            RankingConfiguration(
                f"only:{signal_name}", f"{signal_name} alone", ConfigurationKind.SINGLE_SIGNAL, overrides
            )
        )
    for signal_name, weight_setting in weight_settings.items():
        other_weights_in_use = [
            other
            for other in weight_settings.values()
            if other != weight_setting and getattr(screening_settings, other) > 0
        ]
        if getattr(screening_settings, weight_setting) > 0 and other_weights_in_use:
            configurations.append(
                RankingConfiguration(
                    f"without:{signal_name}",
                    f"every signal except {signal_name}",
                    ConfigurationKind.WITHOUT_SIGNAL,
                    {weight_setting: 0.0},
                )
            )
    if oracle_triage:
        configurations.append(
            RankingConfiguration(
                ORACLE_TRIAGE_NAME,
                f"the configured ranker, then triage of its first {ORACLE_TRIAGE_SHORTLIST} by a perfect rater",
                ConfigurationKind.ORACLE_TRIAGE,
            )
        )
    return tuple(configurations)
