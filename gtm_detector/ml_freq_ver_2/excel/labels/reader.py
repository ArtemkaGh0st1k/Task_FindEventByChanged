import pandas as pd
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[4]
LABEL_DIR = PROJECT_DIR / "gtm_detector"/ "ml_freq_ver_2" / "excel" / "labels"
LABEL_EXCEL_PATH = PROJECT_DIR / "resources" / "labeled_data.xlsx"

class LabelExcelReader:
    def __init__(self, label_excel_path = LABEL_EXCEL_PATH):
        self.label_excel_path = label_excel_path
        self.label_parquet_path = LABEL_DIR / "label.parquet"
        self.COLUMNS = \
        {
            "Куст" : "cluster_id",
            "Скважина" : "well_id",
            "Причина прекращения мониторинга" : "reason_stop",
            "дата начала мониторинга" : "start_date",
            "дата окончания мониторинга" : "end_date",
            "Текущее значение" : "before_f",
            "Новое значение" : "after_f"
        }

    def read(self,
              req_sheets : list[str] = ["Лист1"],
              req_cols : list = [0, 1, 5, 6, 7, 8, 9]) -> pd.DataFrame:

        """
        Чтение размеченных данных.
        Сохранение после первого чтение в формате `parquet`,
        для ускорения повторного чтения.
        """

        if self.label_parquet_path.exists():
            return pd.read_parquet(self.label_parquet_path)
        
        label_table = pd.read_excel(self.label_excel_path,
                                    sheet_name=req_sheets,
                                    usecols=req_cols).get(req_sheets[0])
        label_table = label_table[list(self.COLUMNS)].rename(columns=self.COLUMNS)

        # очитска типов данных, приведение к единому формату

        label_table["cluster_id"] = label_table["cluster_id"].astype(str)
        label_table["well_id"] = label_table["well_id"].astype(str)
        label_table["reason_stop"] = label_table["reason_stop"].astype(str)
        label_table["after_f"] = pd.to_numeric(label_table["after_f"], errors="coerce").astype(float)
        label_table["before_f"] = pd.to_numeric(label_table["before_f"], errors="coerce").astype(float)
        label_table["start_date"] = pd.to_datetime(label_table["start_date"], dayfirst=True, errors="coerce")
        label_table["end_date"] = pd.to_datetime(label_table["end_date"], dayfirst=True, errors="coerce")
        
        self.to_parquet(label_table)

        
    def to_parquet(self, df : pd.DataFrame):
        df.to_parquet(self.label_parquet_path)