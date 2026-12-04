from gtm_detector.ml_freq.data.analysis import WellDataAnalyser
from gtm_detector.ml_freq.data.dataset import MergedWellRepository
from gtm_detector.ml_freq.config import DataConfig


if __name__ == "__main__":
    analyser = WellDataAnalyser()

    cfg = DataConfig()
    well_repo = MergedWellRepository(cfg.statistics, cfg.labels)
    wells = well_repo.load()

    report = analyser.analyze(wells)

    print("=== Общая сводка ===")
    report.summary.to_csv(analyser.save_dir / "summary.csv", index=True, header=False)
    print(report.summary.to_string())

    print("\n=== Распределение событий по скважинам ===")
    report.wells_distribution.to_csv(analyser.save_dir / "wells_distribution.csv", index=False)
    print(report.wells_distribution.to_string(index=False))

    print("\n=== Статистика длительности (завершённые), дн ===")
    report.duration_stats.to_csv(analyser.save_dir / "duration_stats.csv", index=True, header=False)
    print(report.duration_stats.to_string())

    print("\n=== Статистика пауз между соседними событиями, дн ===")
    report.gap_stats.to_csv(analyser.save_dir / "gap_stats.csv", index=True, header=False)
    print(report.gap_stats.to_string())

    analyser.plot(report)
    