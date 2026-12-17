from pathlib import Path



class GlobalConfig:
    """Общие пути, ссылки, ресурсы для проекта"""

    PROJECT_DIR = Path(__file__).resolve().parents[2]   # корень проекта

    STATS_DIR = PROJECT_DIR / "resources" / "statistics"        # папка со статистикой

    LABEL_DIR = PROJECT_DIR / "gtm_detector"/ "ml_freq_ver_2" / "excel" / "labels"  # папка с метками
    LABEL_EXCEL_PATH = PROJECT_DIR / "resources" / "labeled_data.xlsx"      # файл с разметками от технологов
