import pandas as pd
from pathlib import Path
from openpyxl.utils import column_index_from_string


PROJECT_DIR = Path(__file__).resolve().parents[4]
STATS_DIR = PROJECT_DIR / "resources" / "statistics"


class StatsExcelReader:

    FILES = "*/*.xlsx"

    def __init__(self, stats_dir : Path = STATS_DIR):
        self.stats_dir = stats_dir

        self.half_year_stats = \
            {
                "start_20" : pd.date_range(start="2020-01-01", end="2020-06-30", freq="1D"),
                "end_20" : pd.date_range(start="2020-07-01", end="2020-12-31", freq="1D"),
                "start_21" : pd.date_range(start="2021-01-01", end="2021-06-30", freq="1D"),
                "end_21" : pd.date_range(start="2021-07-01", end="2021-12-31", freq="1D"),
                "start_22" : pd.date_range(start="2022-01-01", end="2022-06-30", freq="1D"),
                "end_22" : pd.date_range(start="2022-07-01", end="2022-12-31", freq="1D"),
                "start_23" : pd.date_range(start="2023-01-01", end="2023-06-30", freq="1D"),
                "end_23" : pd.date_range(start="2023-07-01", end="2023-12-31", freq="1D"),
                "start_24" : pd.date_range(start="2024-01-01", end="2024-06-30", freq="1D"),
                "end_24" : pd.date_range(start="2024-07-01", end="2024-12-31", freq="1D"),
                "start_25" : pd.date_range(start="2025-01-01", end="2025-06-30", freq="1D"),
                "end_25" : pd.date_range(start="2025-07-01", end="2025-12-31", freq="1D"),
                "start_26" : pd.date_range(start="2026-01-01", end="2026-06-30", freq="1D"),
                "end_26" : pd.date_range(start="2026-07-01", end="2026-12-31", freq="1D")
            }

        self.year_stats = \
            {
                "20" : self._merge_half_year_stats(self.half_year_stats['start_20'], self.half_year_stats['end_20']),
                "21" : self._merge_half_year_stats(self.half_year_stats['start_21'], self.half_year_stats['end_21']),
                "22" : self._merge_half_year_stats(self.half_year_stats['start_22'], self.half_year_stats['end_22']),
                "23" : self._merge_half_year_stats(self.half_year_stats['start_23'], self.half_year_stats['end_23']),
                "24" : self._merge_half_year_stats(self.half_year_stats['start_24'], self.half_year_stats['end_24']),
                "25" : self._merge_half_year_stats(self.half_year_stats['start_25'], self.half_year_stats['end_25']),
                "26" : self._merge_half_year_stats(self.half_year_stats['start_26'], self.half_year_stats['end_26'])
            }

    
    def files(self) -> list[Path]:
        return sorted(self.stats_dir.glob(self.FILES))


    def read(self, 
             req_sheets = ["Qж", "Обв", "Qн", "Fэцн ТМ(сут)"],     # Qж, Обв, Qн, F
             req_columns = ['F', 'J'],      # скв, куст
             start_col_date = 'U'):         # столбец нач даты

        files = self.files()
        #if len(files) % 2 == 1 or len(files) % 4 == 1:
        #    return FileNotFoundError("Число полугодовых выгрузок должно быть четным!")

        # идут по порядку (с меньш года до большего)

        cur_year = 26
        for file, (half_y, date) in zip(files, self.half_year_stats.items(), strict=True):
            with pd.ExcelFile(file) as xls:
                for sheet in req_sheets:
                    df = pd.read_excel(xls, sheet_name=sheet, header = 0, skiprows=2)

                    for _, row in df.iterrows():
                        well_id = row[f'Unnamed: {column_index_from_string(req_columns[0]) - 1}']
                        cluster_id = row[f'Unnamed: {column_index_from_string(req_columns[1]) - 1}']
                        values = row.iloc[column_index_from_string(start_col_date) - 1 :]

                    print(df.head(5))
                    
                    print(f"Посл.строк: {df.ioc[-1]}")
                

    def _merge_half_year_stats(self, h1 : pd.DatetimeIndex, h2 : pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Склеивает два полугода в один год"""

        if len(h1) > 0 and len(h2) > 0:
            return h1.union(h2)
