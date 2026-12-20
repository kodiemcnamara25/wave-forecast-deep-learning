import numpy as np

from wavecast.data.parse import clean_and_encode, parse_ndbc_text, to_hourly

NEW_FORMAT = """#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi    ft
2022 01 01 00 00 270  8.0 10.0  1.50  8.00  6.10 180 1015.2   5.0   8.0   2.0 99.0 99.00
2022 01 01 00 30 999 99.0 99.0 99.00 99.00 99.00 999 9999.0 999.0 999.0 999.0 99.0 99.00
2022 01 01 01 00  90  6.0  8.0  1.20  7.00  5.50 170 1014.0   5.5   8.1   2.0 99.0 99.00
"""

OLD_FORMAT = """#YY  MM DD hh WD WSPD GST  WVHT   DPD   APD MWD  BAR  ATMP  WTMP  DEWP  VIS  TIDE
#yr  mo dy hr degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi    ft
99 12 31 23 250 7.0 9.0 2.10 9.00 6.00 200 1012.0 4.0 7.0 1.0 99.0 99.00
"""


def test_parse_new_format_and_sentinels():
    df = parse_ndbc_text(NEW_FORMAT)
    assert len(df) == 3
    clean = clean_and_encode(df)
    # sentinel row (00:30) must be entirely NaN for measured variables
    row = clean.iloc[1]
    assert np.isnan(row["WVHT"]) and np.isnan(row["PRES"]) and np.isnan(row["WSPD"])
    assert "WDIR" not in clean.columns and "WDIR_sin" in clean.columns  # raw degrees removed


def test_hourly_resample_averages_valid_values():
    clean = clean_and_encode(parse_ndbc_text(NEW_FORMAT))
    hourly = to_hourly(clean)
    assert hourly.index.freq is not None
    assert hourly.loc["2022-01-01 00:00", "WVHT"] == 1.5  # NaN half-hour ignored, not averaged in


def test_parse_old_format_two_digit_year_and_bar_rename():
    df = parse_ndbc_text(OLD_FORMAT)
    assert df.index[0].year == 1999
    assert "PRES" in df.columns and "WDIR" in df.columns
