import xml.etree.ElementTree as ET
import numpy as np

def parse_xml(path):
    """
    Extract metadata safely from XML
    """

    try:
        tree = ET.parse(path)
        root = tree.getroot()

        # -------------------------
        # CLASS
        # -------------------------
        class_id = root.findtext(".//ClassId")

        # -------------------------
        # LOCATION
        # -------------------------
        lat = root.findtext(".//Latitude")
        lon = root.findtext(".//Longitude")

        lat = float(lat) if lat else 0.0
        lon = float(lon) if lon else 0.0

        # -------------------------
        # DATE → MONTH (cyclic)
        # -------------------------
        date = root.findtext(".//Date") or "0/0/0"

        try:
            _, m, _ = date.split("/")
            m = int(m)
        except:
            m = 0

        month_sin = np.sin(2 * np.pi * m / 12)
        month_cos = np.cos(2 * np.pi * m / 12)

        # -------------------------
        # TYPE (FIXED)
        # -------------------------
        type_ = (root.findtext(".//Type") or "").lower()

        type_scan = int(type_ == "scan")
        type_photo = int(type_ == "photograph")
        type_pseudo = int(type_ == "pseudoscan")

        return {
            "ClassId": class_id,
            "Latitude": lat,
            "Longitude": lon,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "type_scan": type_scan,
            "type_photo": type_photo,
            "type_pseudo": type_pseudo
        }

    except Exception as e:
        print("XML ERROR:", path, e)
        return None