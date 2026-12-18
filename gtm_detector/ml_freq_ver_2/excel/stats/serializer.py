import pickle
from pathlib import Path
import pandas as pd

from ...data.well import Well
from gtm_detector.ml_freq_ver_2.config import GlobalConfig



class StatsSerializer:


    @staticmethod
    def save_wells(clean_wells : list[tuple[pd.DatetimeIndex, list[dict]]],
                   dir_path : Path = GlobalConfig.STATS_DIR):

        path = dir_path / "half_year_wells.joblib"
        with open(path, "wb") as f:
            pickle.dump(clean_wells, f)

    
    def load_wells(path : Path = None) -> list[tuple[pd.DatetimeIndex, list[dict]]]:
        if not path:
            path = GlobalConfig.STATS_DIR / "half_year_wells.joblib"
        with open(path, "rb") as f:
            return pickle.load(f)

        