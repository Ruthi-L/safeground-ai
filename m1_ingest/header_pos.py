"""Print the station name and header position of a RINEX obs file as a stations.yaml block."""
import sys
from pyproj import Transformer

path = sys.argv[1]
name, xyz = None, None
with open(path, "r", errors="ignore") as f:
    for line in f:
        if "MARKER NAME" in line:
            name = line[:60].strip()
        if "APPROX POSITION XYZ" in line:
            xyz = [float(v) for v in line[:60].split()]
        if "END OF HEADER" in line:
            break

lon, lat, h = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True).transform(*xyz)
print(f"{name}:\n  lat: {lat:.8f}\n  lon: {lon:.8f}\n  h: {h:.3f}")