from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import CONTEXT_DAYS
from .models import WellSeries
from ..config import PROJECT_ROOT


@dataclass(frozen=True)
class LabelGeometryReport:
    """Сводный отчёт по геометрии размеченных событий."""

    summary: pd.Series
    wells_distribution: pd.DataFrame
    events: pd.DataFrame
    duration_stats: pd.Series
    gap_stats: pd.Series


class WellDataAnalyser:
    """Анализ разметки и временной геометрии событий по скважинам."""

    def __init__(self,
                 context_days: int = CONTEXT_DAYS,
                 save_dir : str | Path = None) -> None:
        self.context_days = context_days
        if not save_dir:
            self.save_dir = PROJECT_ROOT / "results" / "ml_freq" / "analysis"

    def analyze(self, wells: Sequence[WellSeries]) -> LabelGeometryReport:
        events = self.events_table(wells)
        wells_dist = self.wells_event_distribution(wells)

        completed_durations = events.loc[events["завершено"], "длительность, дн"].to_numpy(dtype=float)
        gaps = events["пауза до след., дн"].dropna().to_numpy(dtype=float)

        total_wells = len(wells)
        labeled_wells = sum(1 for w in wells if w.labels)
        total_events = len(events)
        censored_count = int(events["censored"].sum()) if total_events else 0
        open_end_count = int(events["окончание"].isna().sum()) if total_events else 0
        merged_windows = int(events["окна_сливаются"].sum()) if total_events else 0

        summary = pd.Series(
            {
                "всего скважин": total_wells,
                "скважин с разметкой": labeled_wells,
                "скважин без разметки": total_wells - labeled_wells,
                "всего мероприятий": total_events,
                "завершённых мероприятий": len(completed_durations),
                "цензурированных (censored)": censored_count,
                "доля censored, %": round(censored_count / total_events * 100, 1) if total_events else 0.0,
                "без даты окончания (end=None)": open_end_count,
                "пар со слиянием окон context_days": merged_windows,
                "доля слияний от всех пауз, %": round(merged_windows / len(gaps) * 100, 1) if len(gaps) else 0.0,
            }
        )

        return LabelGeometryReport(
            summary=summary,
            wells_distribution=wells_dist,
            events=events,
            duration_stats=self._series_stats(completed_durations),
            gap_stats=self._series_stats(gaps),
        )

    def events_table(self, wells: Sequence[WellSeries]) -> pd.DataFrame:
        """Таблица всех мероприятий с длительностью и расстоянием до следующего события."""
        rows: list[dict] = []
        for well in wells:
            if not len(well):
                continue
            last_day = well.dates[-1]
            labels = sorted(well.labels, key=lambda lbl: lbl.start)

            for idx, lbl in enumerate(labels):
                effective_end = lbl.end or last_day
                duration_days = (effective_end - lbl.start).days + 1
                is_completed = (lbl.end is not None) and (not lbl.censored)

                gap_days: int | None = None
                if idx + 1 < len(labels) and lbl.end is not None:
                    gap_days = (labels[idx + 1].start - lbl.end).days - 1

                rows.append(
                    {
                        "скважина": well.number,
                        "куст": well.cluster,
                        "начало": lbl.start,
                        "окончание": lbl.end,
                        "длительность, дн": duration_days,
                        "censored": lbl.censored,
                        "завершено": is_completed,
                        "пауза до след., дн": gap_days,
                        "окна_сливаются": bool(gap_days is not None and gap_days <= 2 * self.context_days),
                    }
                )

        columns = [
            "скважина",
            "куст",
            "начало",
            "окончание",
            "длительность, дн",
            "censored",
            "завершено",
            "пауза до след., дн",
            "окна_сливаются",
        ]
        return pd.DataFrame(rows, columns=columns)

    def wells_event_distribution(
        self, wells: Sequence[WellSeries], max_bucket: int = 3
    ) -> pd.DataFrame:
        """Распределение числа мероприятий по скважинам (с группировкой хвоста в max_bucket+)."""
        counts = [len(w.labels) for w in wells]
        total_wells = len(wells)
        buckets = [min(c, max_bucket) for c in counts]

        rows = []
        for b in range(max_bucket + 1):
            label = f"{b}+" if b == max_bucket else str(b)
            n_wells = sum(1 for x in buckets if x == b)
            n_events = sum(c for c, x in zip(counts, buckets, strict=True) if x == b)
            rows.append(
                {
                    "мероприятий на скважину": label,
                    "скважин": n_wells,
                    "доля скважин, %": round(n_wells / total_wells * 100, 1) if total_wells else 0.0,
                    "всего мероприятий": n_events,
                }
            )
        return pd.DataFrame(rows)

    def plot(self, report: LabelGeometryReport) -> None:
        """Визуализация распределений длительности, числа событий и пауз между ними."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

        completed = report.events.loc[report.events["завершено"], "длительность, дн"]
        axes[0].hist(completed, bins=25, color="tab:blue", edgecolor="white", alpha=0.85)
        if not completed.empty:
            axes[0].axvline(completed.median(), color="tab:red", ls="--", label=f"Медиана: {completed.median():.0f} дн")
            axes[0].legend()
        axes[0].set_title("Длительность завершённых событий")
        axes[0].set_xlabel("Дней")
        axes[0].set_ylabel("Количество событий")
        axes[0].grid(True, alpha=0.3)

        dist = report.wells_distribution
        axes[1].bar(dist["мероприятий на скважину"], dist["скважин"], color="tab:green", alpha=0.85)
        axes[1].set_title("Распределение событий по скважинам")
        axes[1].set_xlabel("Мероприятий на скважину")
        axes[1].set_ylabel("Количество скважин")
        axes[1].grid(True, axis="y", alpha=0.3)

        gaps = report.events["пауза до след., дн"].dropna()
        axes[2].hist(gaps, bins=25, color="tab:orange", edgecolor="white", alpha=0.85)
        axes[2].axvline(
            2 * self.context_days,
            color="tab:red",
            ls="--",
            label=f"2 × context_days ({2 * self.context_days} дн)",
        )
        axes[2].set_title("Пауза между соседними событиями")
        axes[2].set_xlabel("Дней между end и следующим start")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.save_dir / "analysis_distributions.png", dpi=300)
        plt.show()

    @staticmethod
    def _series_stats(values: np.ndarray) -> pd.Series:
        index = ["count", "min", "q05", "q25", "median", "mean", "q75", "q95", "max"]
        if len(values) == 0:
            return pd.Series([0] + [np.nan] * (len(index) - 1), index=index)
        return pd.Series(
            [
                int(len(values)),
                round(float(np.min(values)), 1),
                round(float(np.quantile(values, 0.05)), 1),
                round(float(np.quantile(values, 0.25)), 1),
                round(float(np.median(values)), 1),
                round(float(np.mean(values)), 1),
                round(float(np.quantile(values, 0.75)), 1),
                round(float(np.quantile(values, 0.95)), 1),
                round(float(np.max(values)), 1),
            ],
            index=index,
        )