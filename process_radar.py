#!/usr/bin/env python3
"""Radar regional de AEMET -> PNG transparente en Web Mercator + frames.json.

Uso normal (GitHub Actions):   python process_radar.py
Prueba con un GIF local:       python process_radar.py --file radar.gif --out salida
Crear la máscara de bordes:    python process_radar.py --make-mask gif_sin_lluvia.gif
"""
import argparse, hashlib, io, json, math, os, socket, sys, time
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime

import xml.etree.ElementTree as ET

import numpy as np
import requests
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates

# ---------------- Configuración ----------------
RADAR = os.environ.get("AEMET_RADAR", "sa")
# Confirma este endpoint con el que usaste en el Swagger de AEMET:
API_URL = "https://opendata.aemet.es/opendata/api/red/radar/regional/{radar}"
KEEP = 13                      # frames que se conservan (13 x 10 min = 2 h)
SRC_PREFIX = "radar/"          # carpeta de los PNG respecto a index.html
MASK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "border_mask.png")

# Georreferenciación calibrada con la costa del propio GIF (proyección acimutal equidistante)
LAT0, LON0, PX_PER_KM = 43.4825, -6.3321, 1.0117
CENTER, RADIUS_PX = 240.0, 238
EARTH_KM = 6371.0

# Zona de salida (S, O, N, E) y ancho en píxeles. Debe coincidir con el visor.
BOUNDS = (42.4, -8.4, 44.6, -3.4)
OUT_W = 1100

# Colores exactos de la leyenda de AEMET -> dBZ (valor de la etiqueta de cada caja)
LEGEND = {(0, 0, 252): 12, (0, 148, 252): 18, (0, 252, 252): 24, (67, 131, 35): 30,
          (0, 192, 0): 36, (0, 255, 0): 42, (255, 255, 0): 48, (255, 187, 0): 54,
          (255, 127, 0): 60, (255, 0, 0): 66, (200, 0, 90): 72}
BORDER_COLOR = (255, 255, 0)   # los límites del mapa usan el mismo amarillo que 48 dBZ
NO_ECHO = 8.0                  # valor de "sin eco" para interpolar bordes suaves

# Paleta propia: (dBZ, RGB, opacidad)
PAL = [(10, (110, 190, 255), 0.0), (16, (90, 170, 255), .55), (24, (45, 125, 245), .8),
       (30, (40, 190, 100), .9), (36, (170, 220, 50), .92), (41, (250, 225, 40), .95),
       (46, (255, 150, 30), .96), (52, (235, 50, 40), .97), (58, (200, 40, 190), .98),
       (65, (245, 230, 255), 1.0)]


# Capas de satélite de EUMETView: clave del visor -> (capa, ancho de la petición en píxeles).
# El ancho se ajusta a la resolución real de cada capa para no perder detalle ni ampliar de más:
#   truecolour: 0,5 km (solo de día) | ir105_hrfi: 1 km (día y noche) | geocolour: ~2 km (día y noche)
SAT_LAYERS = {"truecolour": "mtg_fd:rgb_truecolour", "ir105": "mtg_fd:ir105_hrfi", "geocolour": "mtg_fd:rgb_geocolour"}
SAT_REQ = {"truecolour": 1000, "ir105": 500, "geocolour": 300}
SAT_BOUNDS = (41.6, -9.4, 45.2, -2.6)   # S, O, N, E: más amplio que el radar para que no se vean bordes
SAT_OUT_W = 2000   # se amplía con Lanczos: en pantallas de alta densidad (Retina) se ve más suave
WMS_URL = "https://view.eumetsat.int/geoserver/{ws}/wms"


# ---------------- Satélite ----------------
def latest_time(extent):
    parts = [x.strip() for x in extent.split(",") if x.strip()]
    last = parts[-1] if parts else ""
    return last.split("/")[1] if "/" in last else last


def sat_times():
    """Hora más reciente de cada capa, leída del GetCapabilities. Si falla, devuelve {}."""
    out = {}
    try:
        for ws in sorted({l.split(":")[0] for l in SAT_LAYERS.values()}):
            r = requests.get(WMS_URL.format(ws=ws), timeout=60,
                             params={"service": "WMS", "version": "1.3.0", "request": "GetCapabilities"})
            r.raise_for_status()
            names = []
            for layer in ET.fromstring(r.content).iter():
                if layer.tag.split("}")[-1] != "Layer":
                    continue
                name = next((c.text.strip() for c in layer if c.tag.split("}")[-1] == "Name" and c.text), None)
                dim = next((c for c in layer if c.tag.split("}")[-1] == "Dimension" and c.get("name") == "time"), None)
                if name:
                    names.append(name)
                full = name if (name and ":" in name) else f"{ws}:{name}"
                if full in SAT_LAYERS.values():
                    name = full
                    dims = [(c.get("name"), (c.text or "")[:70]) for c in layer if c.tag.split("}")[-1] == "Dimension"]
                    print(f"Dimensiones de {name}:", dims)
                    if dim is None:
                        dim = next((c for c in layer if c.tag.split("}")[-1] == "Dimension" and (c.get("name") or "").lower() == "time"), None)
                    if dim is not None and dim.text:
                        out[name] = latest_time(dim.text)
            print(f"Capas disponibles en {ws}:", ", ".join(names[:80]))
    except Exception as e:
        print("No se pudo leer el GetCapabilities del satélite:", e)
    return out


def merc(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def get_sat_image(layer, t, req_w):
    """Una sola petición GetMap (misma hora para toda la imagen). Devuelve (imagen, hora_usada)."""
    s, w, n, e = SAT_BOUNDS
    r_m = 6378137.0
    bbox = [r_m * math.radians(w), r_m * merc(s), r_m * math.radians(e), r_m * merc(n)]
    h = round(SAT_OUT_W * (merc(n) - merc(s)) / math.radians(e - w))
    base = {"service": "WMS", "version": "1.3.0", "request": "GetMap", "layers": layer, "styles": "",
            "crs": "EPSG:3857", "bbox": ",".join(f"{v:.1f}" for v in bbox),
            "width": req_w, "height": round(h * req_w / SAT_OUT_W), "format": "image/png", "transparent": "false"}
    tries = [({**base, "time": t}, t), (base, None)] if t else [(base, None)]
    for params, used in tries:
        try:
            r = requests.get(WMS_URL.format(ws=layer.split(":")[0]), params=params, timeout=90)
            if r.ok and r.headers.get("Content-Type", "").startswith("image"):
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                img = img.resize((SAT_OUT_W, h), Image.LANCZOS)
                if req_w >= 500:   # un poco de nitidez para recuperar bordes tras ampliar (no en la capa de baja resolución)
                    img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=70, threshold=2))
                return img, used
            print(f"GetMap {layer} (time={used}) -> HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            print(f"GetMap {layer} falló:", e)
    return None, None


def update_sat(out_dir):
    """Genera/actualiza sat.json y las imágenes de satélite. Devuelve los archivos a subir."""
    prev = REMOTE.get("sat.json") or load_http("sat.json")
    prev_layers = prev.get("layers", {})
    times, files, layers = sat_times(), [], {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for key, layer in SAT_LAYERS.items():
        t = times.get(layer)
        old = prev_layers.get(key)
        if old and t and old.get("t") == t:          # ya tenemos esa imagen: no se vuelve a pedir
            layers[key] = old
            continue
        img, used = get_sat_image(layer, t, SAT_REQ[key])
        if img is None:
            if old:
                layers[key] = old
            continue
        fname = f"sat_{key}.jpg"
        img.save(os.path.join(out_dir, fname), quality=84, optimize=True)
        layers[key] = {"t": used, "u": now, "src": SRC_PREFIX + fname}
        files.append(fname)
        print(f"Satélite {key}: hora={used or 'sin hora fija'}, {os.path.getsize(os.path.join(out_dir, fname)) // 1024} KB")
    s, w, n, e = SAT_BOUNDS
    with open(os.path.join(out_dir, "sat.json"), "w") as f:
        json.dump({"updated": now, "bounds": [[s, w], [n, e]], "layers": layers}, f, indent=1)
    return files + ["sat.json"]


# ---------------- Descarga ----------------
def get(url, headers=None, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 200:
                return r
            print(f"HTTP {r.status_code} en {url.split('?')[0]}: {r.text[:200]}")
        except requests.RequestException as e:
            print("Error de red:", e)
        time.sleep(5 * (i + 1))
    raise RuntimeError(f"No se pudo descargar {url.split('?')[0]}")


def download_gif(key):
    meta = get(API_URL.format(radar=RADAR), {"api_key": key}).json()
    print("Respuesta API:", {k: (v if k != "datos" and k != "metadatos" else "...") for k, v in meta.items()})
    if meta.get("estado") != 200:
        raise RuntimeError(f"La API no devolvió datos: {meta}")
    r = get(meta["datos"])
    lm = r.headers.get("Last-Modified")
    when = parsedate_to_datetime(lm) if lm else datetime.now(timezone.utc)
    return r.content, when


# ---------------- Decodificación ----------------
def load_mask():
    if not os.path.exists(MASK_FILE):
        sys.exit(f"Falta {MASK_FILE}. Créala con --make-mask usando un GIF sin lluvia.")
    return np.array(Image.open(MASK_FILE).convert("L")) > 0


def make_mask(gif_path):
    a = np.array(Image.open(gif_path).convert("RGB"))[:480]
    m = np.all(a == BORDER_COLOR, axis=-1)
    Image.fromarray((m * 255).astype("uint8")).save(MASK_FILE)
    print(f"Máscara guardada: {m.sum()} píxeles de borde")


def decode(gif_bytes, border):
    a = np.array(Image.open(io.BytesIO(gif_bytes)).convert("RGB"))[:480, :480]
    v = np.full(a.shape[:2], NO_ECHO, dtype=np.float32)
    for col, dbz in LEGEND.items():
        m = np.all(a == col, axis=-1)
        if col == BORDER_COLOR:
            m &= ~border          # amarillo fuera de la máscara = eco real de 48 dBZ
        v[m] = dbz
    yy, xx = np.mgrid[0:480, 0:480]
    v[(xx + .5 - CENTER) ** 2 + (yy + .5 - CENTER) ** 2 > RADIUS_PX ** 2] = NO_ECHO
    return v


# ---------------- Reproyección ----------------
def forward(lat, lon):
    p0, l0, p, l = map(np.radians, (LAT0, LON0, lat, lon))
    c = np.arccos(np.clip(np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l - l0), -1, 1))
    k = np.where(c < 1e-9, 1.0, c / np.sin(c + 1e-12))
    x = EARTH_KM * k * np.cos(p) * np.sin(l - l0)
    y = EARTH_KM * k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(l - l0))
    return CENTER + x * PX_PER_KM, CENTER - y * PX_PER_KM


def merc(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def grid():
    s, w, n, e = BOUNDS
    ys, yn = merc(s), merc(n)
    h = round(OUT_W * (yn - ys) / math.radians(e - w))
    lon = w + (np.arange(OUT_W) + .5) / OUT_W * (e - w)
    y = yn - (np.arange(h) + .5) / h * (yn - ys)
    lat = np.degrees(2 * np.arctan(np.exp(y)) - math.pi / 2)
    return np.meshgrid(lon, lat)


def render(v):
    lon, lat = grid()
    x, y = forward(lat, lon)
    s = map_coordinates(v, [y - .5, x - .5], order=1, mode="constant", cval=NO_ECHO)
    d = [p[0] for p in PAL]
    rgba = np.zeros(s.shape + (4,), dtype=np.uint8)
    for i in range(3):
        rgba[..., i] = np.interp(s, d, [p[1][i] for p in PAL])
    rgba[..., 3] = np.interp(s, d, [p[2] * 255 for p in PAL])
    return Image.fromarray(rgba, "RGBA")


# ---------------- Publicación ----------------
REMOTE = {}   # frames.json y sat.json leídos del hosting por FTP


def load_http(name):
    site = os.environ.get("SITE_URL", "").rstrip("/")
    if not site:
        return {}
    try:
        r = requests.get(f"{site}/{name}?{int(time.time())}", headers={"Cache-Control": "no-cache"}, timeout=20)
        return r.json()
    except Exception as e:
        print(f"AVISO: no se pudo leer {name} por HTTP:", e)
        return {}


def load_prev(out_dir):
    p = os.path.join(out_dir, "frames.json")
    if os.path.exists(p):
        return json.load(open(p))
    return REMOTE.get("frames.json") or load_http("frames.json") or {"frames": []}


def ftp_connect():
    """Conecta por IPv4 (los runners de GitHub no tienen IPv6), con reintentos. Prueba FTPS y luego FTP."""
    from ftplib import FTP, FTP_TLS
    host, user, pw, folder = (os.environ[k] for k in ("FTP_HOST", "FTP_USER", "FTP_PASS", "FTP_DIR"))
    try:
        ip = socket.getaddrinfo(host, 21, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    except Exception as e:
        print("No se pudo resolver una dirección IPv4 de FTP_HOST:", e)
        ip = host
    print(f"FTP: {host} -> {ip}")
    err = None
    for attempt in range(3):
        for cls in (FTP_TLS, FTP):
            ftp = cls()
            try:
                ftp.connect(ip, 21, timeout=60)
                ftp.login(user, pw)
                if cls is FTP_TLS:
                    ftp.prot_p()
                ftp.cwd(folder)
                return ftp
            except Exception as e:
                err = e
                print(f"FTP intento {attempt + 1} ({cls.__name__}) falló: {e}")
                try:
                    ftp.close()
                except Exception:
                    pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"No se pudo conectar por FTP: {err}")


def ftp_read_state():
    ftp = ftp_connect()
    for name in ("frames.json", "sat.json"):
        buf = io.BytesIO()
        try:
            ftp.retrbinary("RETR " + name, buf.write)
            REMOTE[name] = json.loads(buf.getvalue().decode())
        except Exception as e:
            print(f"No hay {name} previo en el hosting (normal en la primera ejecución): {e}")
    try:
        ftp.quit()
    except Exception:
        pass


def ftp_publish(out_dir, names, removed):
    ftp = ftp_connect()
    for name in names:
        tmp = name + ".tmp"
        with open(os.path.join(out_dir, name), "rb") as f:
            ftp.storbinary("STOR " + tmp, f)
        try:
            ftp.delete(name)
        except Exception:
            pass
        ftp.rename(tmp, name)
    for name in removed:
        try:
            ftp.delete(name)
        except Exception:
            pass
    try:
        ftp.quit()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="GIF local en vez de descargar de AEMET")
    ap.add_argument("--out", default="salida", help="carpeta de trabajo")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--make-mask", metavar="GIF")
    a = ap.parse_args()
    if a.make_mask:
        return make_mask(a.make_mask)

    if a.file:
        gif, when = open(a.file, "rb").read(), datetime.now(timezone.utc)
    else:
        gif, when = download_gif(os.environ["AEMET_API_KEY"])
    when = when.astimezone(timezone.utc)
    when = when.replace(minute=when.minute // 10 * 10, second=0, microsecond=0)
    digest = hashlib.sha1(gif).hexdigest()[:12]

    os.makedirs(a.out, exist_ok=True)
    if not a.file and not a.no_upload:
        ftp_read_state()
    frames = load_prev(a.out).get("frames", [])
    if frames and frames[-1].get("h") == digest:
        print("Imagen de radar sin cambios; solo se actualiza el satélite.")
        files = update_sat(a.out)
        if not a.no_upload and not a.file:
            ftp_publish(a.out, files, [])
        return

    img = render(decode(gif, load_mask()))
    name = when.strftime("%Y%m%d%H%M") + ".png"
    img.save(os.path.join(a.out, name), optimize=True)

    frames = [f for f in frames if f["src"] != SRC_PREFIX + name]
    frames.append({"t": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "src": SRC_PREFIX + name, "h": digest})
    frames.sort(key=lambda f: f["t"])
    removed = [f["src"][len(SRC_PREFIX):] for f in frames[:-KEEP]]
    frames = frames[-KEEP:]
    s, w, n, e = BOUNDS
    json.dump({"bounds": [[s, w], [n, e]], "frames": frames},
              open(os.path.join(a.out, "frames.json"), "w"), indent=1)
    print(f"Histórico previo leído: {len(frames) - 1 if frames else 0} frames.")
    print(f"Frame {name} listo ({os.path.getsize(os.path.join(a.out, name)) // 1024} KB). Total: {len(frames)}")

    files = [name, "frames.json"] + update_sat(a.out)
    if not a.no_upload and not a.file:
        ftp_publish(a.out, files, removed)
        print("Publicado por FTP.")


if __name__ == "__main__":
    main()
