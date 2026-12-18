import pandas as pd
from pathlib import Path
from openpyxl.utils import column_index_from_string

from gtm_detector.ml_freq_ver_2.data.well import Well
from gtm_detector.ml_freq_ver_2.config import GlobalConfig
from gtm_detector.ml_freq_ver_2.excel.stats.serializer import StatsSerializer


class WellDto:
    def __init__(self, well_id : str, cluster_id : str, values : list[float]):
        self.well_id = well_id
        self.cluster_id = cluster_id
        self.values = values


class StatsExcelReader:

    FILES = "*/*.xlsx"

    def __init__(self, stats_dir : Path = GlobalConfig.STATS_DIR):
        self.stats_dir = stats_dir

        self.sheet_names = \
        {
            "Qж" : "Q_liq",
            "Обв" : "WC",
            "Qн" : "Q_oil",
            "Fэцн ТМ(сут)" : "F"
        }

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
                "end_26" : pd.date_range(start="2026-07-01", end="2026-11-02", freq="1D")           # FIXME: выгрузка была сделана в 26 году, поэтому не до конца года !!!
            }

        self.year_stats = \
            {
                "20" : self._merge_half_year(self.half_year_stats['start_20'], self.half_year_stats['end_20']),
                "21" : self._merge_half_year(self.half_year_stats['start_21'], self.half_year_stats['end_21']),
                "22" : self._merge_half_year(self.half_year_stats['start_22'], self.half_year_stats['end_22']),
                "23" : self._merge_half_year(self.half_year_stats['start_23'], self.half_year_stats['end_23']),
                "24" : self._merge_half_year(self.half_year_stats['start_24'], self.half_year_stats['end_24']),
                "25" : self._merge_half_year(self.half_year_stats['start_25'], self.half_year_stats['end_25']),
                "26" : self._merge_half_year(self.half_year_stats['start_26'], self.half_year_stats['end_26'])
            }

    
    def files(self) -> list[Path]:
        return sorted(self.stats_dir.glob(self.FILES))


    def read(self, 
             req_sheets = ["Qж", "Обв", "Qн", "Fэцн ТМ(сут)"],     # Qж, Обв, Qн, F
             req_columns = ['F', 'J'],                             # скв, куст
             start_col_date = 'U',
             save_file = True) -> tuple[ dict[str, list[Well]] | list[tuple[pd.DatetimeIndex, dict]] ]:                                # столбец нач даты
        """
        Делает полугодовые выгрузки в формате:

        
            "id_скважины",
            "id_куста",
            "дебит нефти",
            "дебит жидкости",
            "обводненость",
            "частота"
        

        Для каждого файла уже заранее настроена временной диапазон (первая/вторая половина года)

        В исходе оператор `return` возвращает список кортежей, где \n
        0 - дата    \n
        1 - список скважин

        Если есть кешированные данные, то загружает уже их, чтобы не тратить время на чтение.
        Данные загружаться уже оищенные, приведенные в струкутуру `Well`.
        """

        if GlobalConfig.CACHE_STATS_HALF_YEAR.exists():
            return StatsSerializer.load_wells()

        files = self.files()

        half_year_wells : list[tuple[pd.DatetimeIndex, dict]] = []
        for file, (half_y, date) in zip(files, self.half_year_stats.items(), strict=True):

            with pd.ExcelFile(file) as xls:

                common_step : int = None            # общий шаг тк сквадины сложены в кучу, но сбор прошел по листам
                wellDtos : list[WellDto] = []       # складываются все скважины по всем req_sheets
                for sheet in req_sheets:
                    df = pd.read_excel(xls, sheet_name=sheet, header = 0, skiprows=2)
                    if not common_step:
                        common_step = len(df)
                    print(df.head(5))

                    for _, row in df.iterrows():        # проходимся по строкам DataFrame
                        well_id = str(row[f'Unnamed: {column_index_from_string(req_columns[0]) - 1}'])
                        cluster_id = str(row[f'Unnamed: {column_index_from_string(req_columns[1]) - 1}'])
                        values = row.iloc[column_index_from_string(start_col_date) - 1 :].astype(float).tolist()

                        wellDto = WellDto(well_id, cluster_id, values)
                        wellDtos.append(wellDto)

                grouped_by_half_year = []           # находим одинаковые скважины со всем req_sheets (допущение: число строк во всех листах одинаково)
                for i in range(common_step):
                    well_group_by_sheet : dict[str, WellDto] = {sh :  wellDtos[i + common_step * idx] for idx, sh in enumerate(req_sheets)}
                    if len(well_group_by_sheet) != len(req_sheets):
                        raise IndexError("Число найденных скважин должно быть равно числу req_sheets!")

                    clean_well : dict[str, str | list[float]] = {}
                    for sh, well in well_group_by_sheet.items():
                        clean_well[self.sheet_names[sh]] = well.values

                    clean_well['well_id'] = well_group_by_sheet.get(req_sheets[0]).well_id
                    clean_well['cluster_id'] = well_group_by_sheet.get(req_sheets[0]).cluster_id
                    
                    grouped_by_half_year.append(clean_well)
                
            half_year_wells.append((date, grouped_by_half_year))
        
        if save_file:
            StatsSerializer.save_wells(half_year_wells)

        return half_year_wells


    def convert_to_well_half_year(self, half_year_wells : list[tuple[pd.DatetimeIndex, list[dict]]]):
        """
        Обработанные полугодовые статистики оборачивает в специальный объект `Well`,
        у которого отдельно доступны поля `well_id` и `cluster_id`.
        Также все необходимые листы `req_sheet` обернуты в `DataFrame`,
        индекс у которого является дата (а именно 1 день). 

        Важно: \n
        Конец 26 года `end_26` был не до конца выгружен. Так что 26 год получится неполный, а до начала ноября.
        """

        if not isinstance(half_year_wells, list):
            raise TypeError(f"half_year_wells имеет не верный тип!")

        clean_wells : dict[str, list[Well]] = {}
        for (hy, _), wells in zip(self.half_year_stats.items(), half_year_wells, strict=True):
            clean_wells[hy] = []

            if not isinstance(hy, str) or not isinstance(_, pd.DatetimeIndex):
                return TypeError(f"{hy.__str__} или {_.__str__} должны иметь необходиме типы") 
            
            datetime = wells[0]
            for well in wells[1]:

                #w_copy = well.copy()
                w_id = well.get('well_id')
                c_id = well.get('cluster_id')

                well.pop('well_id'); well.pop('cluster_id')

                df = pd.DataFrame\
                    (
                        data=well,
                        index=datetime
                    )

                clean_well = Well(w_id, c_id, df)
                clean_wells[hy].append(clean_well)

        return clean_wells


    def _merge_half_year(self, h1 : pd.DatetimeIndex, h2 : pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Склеивает два полугода в один год"""

        if len(h1) > 0 and len(h2) > 0:
            return h1.union(h2)
