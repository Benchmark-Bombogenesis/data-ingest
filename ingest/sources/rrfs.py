"""NOAA RRFS (Rapid Refresh Forecast System) v1, CONUS 3 km, data only.

Source: operational RRFS on AWS Open Data, s3://noaa-rrfs-ops-pds (public HTTPS),
2dfld files. (The old prototype bucket noaa-rrfs-pds stopped updating in Aug 2026.)
The 00/06/12/18z runs go to 84 h; the other hours stop at 18 h, so only the
synoptic runs are used by default. See _cam.py for what is written and the options.
"""

from . import _cam

BASE = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"


class RRFS(_cam.Model):
    name = "NOAA RRFS 3 km"
    attribution = "NOAA/NCEP Rapid Refresh Forecast System (RRFS)"
    inst = {**_cam.INST,
            "tcc": ":TCDC:entire atmosphere (considered as a single layer):{h} hour fcst:",
            "mslp": ":MSLET:mean sea level:{h} hour fcst:"}
    ptype = True   # writes `ptype` from the hourly CRAIN / CSNOW / CFRZR / CICEP flags

    def url(self, run, h):
        return f"{BASE}/rrfs.{run:%Y%m%d}/{run:%H}/rrfs.t{run:%H}z.2dfld.3km.f{h:03d}.conus.grib2"


def fetch(ctx):
    _cam.fetch(ctx, RRFS(), {"max_hour": 84})
