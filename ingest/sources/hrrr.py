"""NOAA HRRR (High-Resolution Rapid Refresh), CONUS 3 km, data only.

Source: HRRR on AWS Open Data, s3://noaa-hrrr-bdp-pds (public HTTPS), wrfsfc files.
The 00/06/12/18z runs go to 48 h; the other hours stop at 18 h, so only the
synoptic runs are used by default. See _cam.py for what is written and the options.
"""

from . import _cam

BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


class HRRR(_cam.Model):
    name = "NOAA HRRR 3 km"
    attribution = "NOAA/NCEP High-Resolution Rapid Refresh (HRRR)"
    inst = _cam.INST
    ptype = True   # writes `ptype` from the hourly CRAIN / CSNOW / CFRZR / CICEP flags

    def url(self, run, h):
        return f"{BASE}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{h:02d}.grib2"


def fetch(ctx):
    _cam.fetch(ctx, HRRR(), {"max_hour": 48})
