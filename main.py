from gtm_detector.ml_freq_ver_2.excel.labels.reader import LabelExcelReader
from gtm_detector.ml_freq_ver_2.excel.labels.eda import LabelEDA
from gtm_detector.ml_freq_ver_2.excel.stats.reader import StatsExcelReader


if __name__ == "__main__":

    #l_reader = LabelExcelReader()
    #df = l_reader.read()

    #l_eda = LabelEDA()
    #l_eda.visualize(df)

    s_reader = StatsExcelReader()
    res = s_reader.read()
    res1 = s_reader.to_dataframe_half_year(res)