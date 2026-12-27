import json
import os
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel
from pyproj import Transformer
from xml.sax.saxutils import escape

app = FastAPI(title="UTM 48N OCR to KML")

# បម្រើរូបភាព និង Static Files ពី Folder assets
app.mount("/assets", StaticFiles(directory="assets"), name="assets")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ត្រូវកំណត់ GEMINI_API_KEY ក្នុង Environment Variable
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

client = genai.Client(api_key=api_key)


class CoordinatePayload(BaseModel):
    x: float
    y: float
    zone: int = 48
    hemisphere: str = "N"
    name: str = "ទីតាំងដី"
    area_m2: str = ""


def utm_to_latlon(x: float, y: float, zone: int = 48, hemisphere: str = "N"):
    epsg = 32600 + zone if hemisphere.upper() == "N" else 32700 + zone
    transformer = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x, y)
    return lat, lon


def _clean_number(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).replace(",", "").strip()
    if not cleaned:
        return None
    return float(cleaned)


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/api/ocr")
async def extract_coordinates(file: UploadFile = File(...)):
    image_bytes = await file.read()
    mime_type = file.content_type or "image/jpeg"

    prompt = """
សូមអានតារាងនិយាមកាពីរូបភាពនេះ ហើយត្រឡប់ជា JSON តែមួយគត់៖
{
  "x": number | null,
  "y": number | null,
  "zone": 48,
  "hemisphere": "N",
  "area_m2": string | null,
  "confidence_note": string
}
កុំបន្ថែមអត្ថបទក្រៅពី JSON។
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw_text = (response.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()
        data = json.loads(raw_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR failed: {e}")

    x_val = None
    y_val = None
    try:
        x_val = _clean_number(data.get("x"))
        y_val = _clean_number(data.get("y"))
    except ValueError:
        x_val, y_val = None, None

    zone_raw = data.get("zone")
    try:
        zone_int = int(zone_raw) if zone_raw is not None else 48
    except (ValueError, TypeError):
        zone_int = 48

    hemi_val = str(data.get("hemisphere") or "N").strip().upper()
    if hemi_val not in ("N", "S"):
        hemi_val = "N"

    lat, lon = None, None
    if x_val is not None and y_val is not None:
        try:
            lat, lon = utm_to_latlon(x_val, y_val, zone_int, hemi_val)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"UTM conversion failed: {e}")

    return {
        "x": x_val,
        "y": y_val,
        "zone": zone_int,
        "hemisphere": hemi_val,
        "area_m2": data.get("area_m2") or "",
        "lat": lat,
        "lon": lon,
        "confidence_note": data.get("confidence_note") or "",
    }


@app.post("/api/kml")
async def generate_kml(payload: CoordinatePayload):
    lat, lon = utm_to_latlon(payload.x, payload.y, payload.zone, payload.hemisphere)
    safe_name = escape(payload.name or "ទីតាំងដី")
    desc = escape(
        f"UTM {payload.zone}{payload.hemisphere}: X={payload.x}, Y={payload.y}"
        + (f" | Area: {payload.area_m2}" if payload.area_m2 else "")
    )

    # A visible red Google Earth placemark plus a camera target at the exact coordinate.
    kml = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{safe_name}</name>
    <Style id="locationPin">
      <IconStyle><scale>1.2</scale><Icon><href>http://maps.google.com/mapfiles/kml/pushpin/red-pushpin.png</href></Icon></IconStyle>
    </Style>
    <Placemark>
      <name>{safe_name}</name>
      <description>{desc}</description>
      <styleUrl>#locationPin</styleUrl>
      <LookAt>
        <longitude>{lon:.8f}</longitude>
        <latitude>{lat:.8f}</latitude>
        <altitude>0</altitude>
        <range>500</range>
        <tilt>0</tilt>
        <heading>0</heading>
      </LookAt>
      <Point><coordinates>{lon:.8f},{lat:.8f},0</coordinates></Point>
    </Placemark>
  </Document>
</kml>
'''
    return Response(
        content=kml,
        media_type="application/vnd.google-earth.kml+xml",
        headers={"Content-Disposition": 'attachment; filename="land_location.kml"'},
    )
