from gtm_detector.ml_freq_ver_2.excel.labels.reader import LabelExcelReader
from gtm_detector.ml_freq_ver_2.excel.labels.eda import LabelEDA
from gtm_detector.ml_freq_ver_2.excel.stats.reader import StatsExcelReader
from gtm_detector.ml_freq_ver_2.excel.stats.serializer import StatsSerializer
from gtm_detector.ml_freq_ver_2.preraration.preprocessing import *


if __name__ == "__main__":

    #l_reader = LabelExcelReader()
    #df = l_reader.read()

    #l_eda = LabelEDA()
    #l_eda.visualize(df)

    #s_reader = StatsExcelReader()
    #wells = s_reader.read()
    #clean_wells = s_reader.convert_to_well_half_year(wells)

    #StatsSerializer.save_wells(clean_wells)

    wells = get_only_year_label()
    label_wells = get_well_by_period(wells)
    check_empty_values(label_wells)
    