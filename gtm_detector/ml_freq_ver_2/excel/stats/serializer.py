import pickle
from pathlib import Path

from ...data.well import Well
from gtm_detector.ml_freq_ver_2.config import GlobalConfig



class StatsSerializer:


    @staticmethod
    def save_wells(clean_wells : dict[str, list[Well]],
                   dir_path : Path = GlobalConfig.STATS_DIR):

        path = dir_path / "half_year_wells.joblib"
        with open(path, "wb") as f:
            pickle.dump(clean_wells, f)

    
    def load_wells(path : Path = None) -> dict[str, list[Well]]:
        if not path:
            path = GlobalConfig.STATS_DIR / "half_year_wells.joblib"
        with open(path, "rb") as f:
            return pickle.load(f)

        