"""
VELTRIX — Backend: Playwright scraping + GPT-4 Vision → modelo 3D paramétrico
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

INSTALACIÓN:
  pip install -r requirements.txt
  playwright install chromium

CONFIGURACIÓN:
  Crea un archivo .env con:
    OPENAI_API_KEY=sk-...

EJECUTAR:
  uvicorn main:app --reload --port 8000

PIPELINE:
  1. Usuario busca "Xiaomi 4 Pro"
  2. Playwright → extrae 4-6 fotos HD del producto
  3. GPT-4 Vision analiza TODAS las imágenes → devuelve JSON con parámetros 3D
     (colores hex exactos, proporciones, componentes, geometría)
  4. Frontend recibe los parámetros y Three.js construye el patinete paramétrico
     con la forma y colores REALES del modelo buscado
  5. Usuario ve su patinete real girando 360° y lo personaliza
"""

import asyncio, base64, hashlib, hmac, json, os, re, secrets, smtplib, sqlite3, threading
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_OK = True
except ImportError:
    PLAYWRIGHT_OK = False

try:
    from openai import AsyncOpenAI
    OPENAI_OK = True
except ImportError:
    OPENAI_OK = False

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="VELTRIX 3D API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

CACHE_DIR = Path("cache"); CACHE_DIR.mkdir(exist_ok=True)

# ─── LOCAL SQL DATABASE (SQLite) ──────────────────────────────────────────────
# Almacena: usuarios/sesiones, líneas de la cesta y pedidos realizados.
# Todo queda en un único fichero local `veltrix.db` (no requiere servidor SQL).
DB_PATH = Path("veltrix.db")
_db_lock = threading.Lock()

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def init_db():
    conn = get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        email        TEXT PRIMARY KEY,
        nombre       TEXT,
        apellidos    TEXT,
        phone        TEXT,
        gender       TEXT,
        dob          TEXT,
        newsletter   INTEGER DEFAULT 0,
        promos       INTEGER DEFAULT 0,
        third_party  INTEGER DEFAULT 0,
        created_at   TEXT,
        updated_at   TEXT
    );
    CREATE TABLE IF NOT EXISTS password_resets (
        token       TEXT PRIMARY KEY,
        email       TEXT NOT NULL,
        created_at  TEXT,
        expires_at  TEXT,
        used        INTEGER DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS sessions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        email       TEXT NOT NULL,
        action      TEXT NOT NULL,   -- login | register | logout | resume
        created_at  TEXT
    );
    CREATE TABLE IF NOT EXISTS cart_items (
        id              TEXT NOT NULL,
        email           TEXT NOT NULL,
        icon            TEXT,
        name            TEXT,
        meta            TEXT,
        price           REAL,
        original_price  REAL,
        type            TEXT,
        updated_at      TEXT,
        PRIMARY KEY (id, email)
    );
    CREATE TABLE IF NOT EXISTS orders (
        order_number     TEXT PRIMARY KEY,
        email            TEXT NOT NULL,
        total            REAL,
        shipping_method  TEXT,
        shipping_cost    REAL,
        shipping_free    INTEGER DEFAULT 1,
        payment_method   TEXT,
        items_json       TEXT,
        created_at       TEXT
    );
    CREATE TABLE IF NOT EXISTS admin_sessions (
        token       TEXT PRIMARY KEY,
        created_at  TEXT,
        expires_at  TEXT
    );
    CREATE TABLE IF NOT EXISTS admin_login_attempts (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        success     INTEGER,
        created_at  TEXT
    );
    CREATE TABLE IF NOT EXISTS products (
        id           TEXT PRIMARY KEY,
        icon         TEXT,
        category     TEXT,
        name         TEXT,
        tag          TEXT,
        description  TEXT,
        price        REAL,
        orig_price   REAL,
        badge        TEXT,
        badge_label  TEXT,
        specs_json   TEXT,
        created_at   TEXT,
        updated_at   TEXT
    );
    CREATE TABLE IF NOT EXISTS notifications (
        id          TEXT PRIMARY KEY,
        type        TEXT,
        title       TEXT,
        detail      TEXT,
        read        INTEGER DEFAULT 0,
        created_at  TEXT
    );
    """)
    # Migración segura: añade columnas de contraseña si la BD ya existía sin ellas
    existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "password_hash" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
    if "password_salt" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN password_salt TEXT")
    conn.commit()
    conn.close()

init_db()

# ─── ADMIN AUTH CONFIG ─────────────────────────────────────────────────────
# La contraseña se guarda hasheada con PBKDF2-HMAC-SHA256 (nunca en texto plano).
# Para cambiarla en producción, define las variables de entorno:
#   ADMIN_PASSWORD=TuNuevaContraseña        (se hashea automáticamente al arrancar)
#   ADMIN_PASSWORD_SALT=una-sal-unica-larga (recomendado cambiarla también)
# o directamente:
#   ADMIN_PASSWORD_HASH=<hash pbkdf2 en hex ya calculado>
ADMIN_SALT = os.getenv("ADMIN_PASSWORD_SALT", "veltrix-static-salt-change-me")
ADMIN_SESSION_MINUTES = 20
ADMIN_MAX_ATTEMPTS = 5
ADMIN_LOCKOUT_WINDOW_SECONDS = 300  # ventana en la que se cuentan los fallos

def hash_password(password: str, salt: str = ADMIN_SALT) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000).hex()

def hash_user_password(password: str, salt: str) -> str:
    """Igual que hash_password pero con una sal distinta por usuario (más seguro que una sal global)."""
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000).hex()

ADMIN_PASSWORD_HASH = os.getenv("ADMIN_PASSWORD_HASH") or hash_password(
    os.getenv("ADMIN_PASSWORD", "VeltrixAdmin#2026")
)

# ─── EMAIL (SMTP de IONOS) ──────────────────────────────────────────────────
# Configura estas variables de entorno (por ejemplo en un archivo .env):
#   SMTP_HOST=smtp.ionos.es          (usa smtp.ionos.de / smtp.ionos.co.uk / smtp.ionos.com
#                                      según el país donde contrataste el correo con IONOS)
#   SMTP_PORT=587
#   SMTP_USER=tú@tudominio.com       (tu dirección de correo completa de IONOS)
#   SMTP_PASSWORD=tu_contraseña_de_correo
#   SMTP_FROM_NAME=VELTRIX           (opcional, nombre que verá el destinatario)
#   FRONTEND_URL=https://tudominio.com   (para construir el enlace del email; usa
#                                          http://localhost:PUERTO mientras pruebas en local)
# Si no configuras SMTP_USER/SMTP_PASSWORD, el email NO se envía: solo se
# imprime en la consola del servidor (modo "demo sin correo real").
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.ionos.es")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER)
SMTP_FROM_NAME = os.getenv("SMTP_FROM_NAME", "VELTRIX")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5500")
EMAIL_CONFIGURED = bool(SMTP_USER and SMTP_PASSWORD)

def send_email_sync(to_email: str, subject: str, html_body: str, text_body: str = "") -> bool:
    """Envío SÍNCRONO y BLOQUEANTE (smtplib no es async) — llamar siempre vía asyncio.to_thread()."""
    if not EMAIL_CONFIGURED:
        print(f"⚠️  SMTP no configurado — email simulado (no se envió de verdad):")
        print(f"    Para: {to_email}\n    Asunto: {subject}\n    {text_body or html_body}")
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"{SMTP_FROM_NAME} <{SMTP_FROM}>"
    msg["To"] = to_email
    if text_body:
        msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.sendmail(SMTP_FROM, [to_email], msg.as_string())
        print(f"✅ Email enviado a {to_email} ({subject})")
        return True
    except Exception as e:
        print(f"❌ Error enviando email a {to_email}: {e}")
        return False

def build_reset_email(reset_link: str) -> tuple[str, str]:
    html = f"""
    <div style="font-family:Arial,Helvetica,sans-serif;max-width:480px;margin:0 auto;color:#1a1a1a">
      <h2 style="letter-spacing:2px;margin-bottom:4px">VEL<span style="color:#00c2d1">TRIX</span></h2>
      <p>Hola,</p>
      <p>Hemos recibido una solicitud para restablecer la contraseña de tu cuenta VELTRIX.</p>
      <p style="margin:28px 0">
        <a href="{reset_link}" style="background:#00e5ff;color:#000;padding:13px 26px;
           text-decoration:none;border-radius:4px;display:inline-block;font-weight:bold;
           letter-spacing:1px">RESTABLECER CONTRASEÑA</a>
      </p>
      <p style="color:#666;font-size:13px">Este enlace caduca en 30 minutos. Si no has solicitado
         este cambio, puedes ignorar este email con total tranquilidad — tu contraseña actual
         seguirá funcionando.</p>
      <p style="color:#999;font-size:12px;margin-top:32px">— El equipo de VELTRIX</p>
    </div>
    """
    text = (f"Restablece tu contraseña de VELTRIX aquí:\n{reset_link}\n\n"
            f"Este enlace caduca en 30 minutos. Si no lo has solicitado tú, ignora este email.")
    return html, text

# ─── SEED: catálogo de productos por defecto (solo si la tabla está vacía) ───
SEED_PRODUCTS = [
    dict(id="p-urban-x1", icon="🛹", category="urban", name="VELTRIX URBAN X1", tag="Uso diario",
         description="El equilibrio perfecto entre autonomía y comodidad para tu día a día en ciudad.",
         price=899, orig_price=None, badge="new", badge_label="NUEVO",
         specs=[["⚡","25","km/h"],["🔋","45","km"],["⚖️","14","kg"]]),
    dict(id="p-racer-v2", icon="🏎️", category="performance", name="VELTRIX RACER V2", tag="Alto rendimiento",
         description="Motor turbo de doble bobinado para quienes no quieren frenar ante nada.",
         price=1249, orig_price=1499, badge="hot", badge_label="OFERTA",
         specs=[["⚡","70","km/h"],["🔋","60","km"],["⚖️","19","kg"]]),
    dict(id="p-terra-off", icon="⛰️", category="offroad", name="VELTRIX TERRA OFF", tag="Todo terreno",
         description="Suspensión doble y neumáticos de taco profundo para salir del asfalto.",
         price=1399, orig_price=None, badge="", badge_label="",
         specs=[["⚡","45","km/h"],["🔋","55","km"],["⚖️","22","kg"]]),
    dict(id="p-aero-pro", icon="✈️", category="premium", name="VELTRIX AERO PRO", tag="Gama alta",
         description="Chasis de fibra de carbono y acabado cromado. El lujo también puede ser rápido.",
         price=1899, orig_price=None, badge="top", badge_label="TOP VENTAS",
         specs=[["⚡","55","km/h"],["🔋","80","km"],["⚖️","17","kg"]]),
    dict(id="p-nano-mini", icon="🪶", category="urban", name="VELTRIX NANO MINI", tag="Compacto y ligero",
         description="Plegable en 2 segundos, cabe en cualquier maletero o bajo tu mesa de trabajo.",
         price=649, orig_price=None, badge="", badge_label="",
         specs=[["⚡","22","km/h"],["🔋","30","km"],["⚖️","11","kg"]]),
    dict(id="p-thunder-x", icon="⚡", category="performance", name="VELTRIX THUNDER X", tag="Potencia extrema",
         description="Doble motor de 2500W cada uno. Construido para quienes piden el límite absoluto.",
         price=2499, orig_price=2899, badge="hot", badge_label="OFERTA",
         specs=[["⚡","95","km/h"],["🔋","90","km"],["⚖️","28","kg"]]),
    dict(id="p-glide-se", icon="🌊", category="premium", name="VELTRIX GLIDE SE", tag="Confort superior",
         description="Suspensión hidráulica adaptativa para la conducción más suave del mercado.",
         price=1599, orig_price=None, badge="", badge_label="",
         specs=[["⚡","40","km/h"],["🔋","65","km"],["⚖️","18","kg"]]),
    dict(id="p-scout-adv", icon="🧭", category="offroad", name="VELTRIX SCOUT ADV", tag="Aventura todo terreno",
         description="GPS integrado, blindaje reforzado y autonomía pensada para expediciones largas.",
         price=1799, orig_price=None, badge="new", badge_label="NUEVO",
         specs=[["⚡","48","km/h"],["🔋","100","km"],["⚖️","24","kg"]]),
]

def seed_products():
    conn = get_db()
    count = conn.execute("SELECT COUNT(*) c FROM products").fetchone()["c"]
    if count == 0:
        with _db_lock:
            for p in SEED_PRODUCTS:
                conn.execute("""
                    INSERT INTO products(id,icon,category,name,tag,description,price,orig_price,badge,badge_label,specs_json,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (p["id"], p["icon"], p["category"], p["name"], p["tag"], p["description"],
                      p["price"], p["orig_price"], p["badge"], p["badge_label"],
                      json.dumps(p["specs"]), now_iso(), now_iso()))
            conn.commit()
    conn.close()

seed_products()

# ─── Pydantic models ──────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str
    max_images: Optional[int] = 5

class SessionEvent(BaseModel):
    """Evento de sesión (login/registro/logout) para el registro local en SQL"""
    email: str
    action: str  # login | register | logout | resume
    nombre: Optional[str] = None
    apellidos: Optional[str] = None
    phone: Optional[str] = None
    gender: Optional[str] = None
    dob: Optional[str] = None
    newsletter: Optional[bool] = False
    promos: Optional[bool] = False
    thirdParty: Optional[bool] = False

class CartItemIn(BaseModel):
    id: str
    icon: Optional[str] = ""
    name: str
    meta: Optional[str] = ""
    price: float
    originalPrice: Optional[float] = None
    type: Optional[str] = "item"

class CartSync(BaseModel):
    """Sustituye por completo el contenido de la cesta guardada para ese email.
    Si un producto ya no está en `items`, se borra de SQL (p.ej. al quitarlo de la cesta)."""
    email: str
    items: list[CartItemIn] = []

class OrderIn(BaseModel):
    email: str
    order_number: str
    total: float
    shipping_method: str = "standard"
    shipping_cost: float = 0
    payment_method: str = ""
    items: list = []

class AdminLoginRequest(BaseModel):
    password: str

class RegisterRequest(BaseModel):
    email: str
    password: str
    nombre: str = ""
    apellidos: str = ""
    phone: str = ""
    gender: str = ""
    dob: str = ""
    newsletter: bool = False
    promos: bool = False
    thirdParty: bool = False

class LoginRequest(BaseModel):
    email: str
    password: str

class ForgotPasswordRequest(BaseModel):
    email: str

class ResetPasswordRequest(BaseModel):
    token: str
    password: str


class ProductIn(BaseModel):
    icon: str
    category: str
    name: str
    tag: str
    description: str
    price: float
    origPrice: Optional[float] = None
    badge: Optional[str] = ""
    badgeLabel: Optional[str] = ""
    specs: list = []   # [[icon, valor, unidad], ...] — 3 elementos, igual que en el frontend

class NotificationIn(BaseModel):
    type: str           # compra | incidencia | devolucion
    title: str
    detail: str = ""

class ScooterParams(BaseModel):
    """Parámetros 3D extraídos por GPT-4 Vision"""
    # Identidad
    brand: str; model: str; name: str
    price: Optional[str] = None
    source_url: str = "#"; source_name: str = "Web"

    # Colores principales (hex)
    color_body: str = "#1a1a2e"        # chasis/cuerpo
    color_deck: str = "#111122"         # plataforma donde se pone el pie
    color_accent: str = "#00e5ff"       # detalles, logos, stripe
    color_wheels: str = "#222233"       # ruedas
    color_handlebar: str = "#0d0d1a"    # manillar
    color_stem: str = "#1a1a2e"         # caña/stem

    # Proporciones normalizadas (relativas, el frontend las escala)
    deck_length: float = 1.0            # 1.0 = referencia base
    deck_width: float = 1.0
    deck_height: float = 1.0
    wheel_radius: float = 1.0           # tamaño ruedas relativo
    wheel_width: float = 1.0
    stem_height: float = 1.0            # altura caña
    handlebar_width: float = 1.0
    boot_height: float = 1.0            # altura carcasa motor/batería

    # Características visuales
    has_fender_front: bool = True       # guardabarros delantero
    has_fender_rear: bool = True        # guardabarros trasero
    has_led_strip: bool = True          # tira LED bajo el deck
    has_display: bool = True            # pantalla en manillar
    has_dual_motor: bool = False        # doble motor (rueda más ancha)
    has_suspension: bool = False        # suspensión visible
    stem_folding: bool = True           # caña plegable (ángulo visual)

    # Acabado
    finish: str = "mate"                # mate | gloss | chrome | matte_rubber
    deck_texture: str = "antislip"      # antislip | carbon | smooth | rubber

    # Especificaciones (para la barra de stats)
    spec_speed_kmh: Optional[int] = None
    spec_range_km: Optional[int] = None
    spec_power_w: Optional[int] = None
    spec_weight_kg: Optional[float] = None

    # Imágenes originales (para referencia en el panel)
    images: list[str] = []
    images_b64: list[str] = []
    description: Optional[str] = None


# ─── Helpers ──────────────────────────────────────────────────────────────────
KNOWN_BRANDS = ["xiaomi","segway","ninebot","razor","kugoo","inokim","dualtron",
                "kaabo","zero","nanrobot","speedway","vsett","pure","niu",
                "unagi","inmotion","decathlon","oxelo"]

def extract_brand_model(name: str, query: str) -> tuple[str, str]:
    combined = (name + " " + query).lower()
    brand = next((b.title() for b in KNOWN_BRANDS if b in combined), query.split()[0].title())
    model = re.sub(re.escape(brand), "", name, flags=re.IGNORECASE).strip(" -–—") or name
    return brand, model

async def url_to_b64(url: str) -> Optional[str]:
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=12,
            headers={"User-Agent":"Mozilla/5.0"}) as c:
            r = await c.get(url)
            if r.status_code == 200:
                ct = r.headers.get("content-type","image/jpeg").split(";")[0]
                return f"data:{ct};base64,{base64.b64encode(r.content).decode()}"
    except Exception as e:
        print(f"  img download failed: {e}")
    return None


# ─── SCRAPER ─────────────────────────────────────────────────────────────────
async def scrape_product(page, query: str) -> dict:
    """Intenta Decathlon → Amazon → PCComponentes → Google Images"""

    async def try_decathlon():
        try:
            await page.goto(f"https://www.decathlon.es/es/search?Ntt={query.replace(' ','+')}",
                            wait_until="domcontentloaded", timeout=18000)
            await page.wait_for_timeout(2000)
            first = (await page.query_selector("a.vtmn-link[href*='/es/p/']") or
                     await page.query_selector("a[data-testid='product-card-link']"))
            if not first: return None
            href = await first.get_attribute("href")
            url = ("https://www.decathlon.es"+href) if href.startswith("/") else href
            await page.goto(url, wait_until="domcontentloaded", timeout=18000)
            await page.wait_for_timeout(1800)
            name_el = await page.query_selector("h1.vtmn-typo_title-2,h1[data-testid='product-name']")
            name = (await name_el.inner_text()).strip() if name_el else query
            price_el = await page.query_selector("[data-testid='display-price'],.vtmn-price")
            price = (await price_el.inner_text()).strip() if price_el else None
            imgs = []
            for img in await page.query_selector_all("img[src*='contents.mediadecathlon'],img[data-testid='product-img']"):
                src = await img.get_attribute("src") or ""
                src = re.sub(r'/\d+x\d+/','/1000x1000/',src)
                if src.startswith("http") and src not in imgs: imgs.append(src)
            specs = {}
            for row in await page.query_selector_all("table.product-characteristics tr,[data-testid='characteristics-row']"):
                t = (await row.inner_text()).strip()
                if ":" in t:
                    k,_,v = t.partition(":"); specs[k.strip()] = v.strip()
            return dict(name=name,price=price,url=url,source="Decathlon",images=imgs[:6],specs=specs)
        except Exception as e:
            print(f"  Decathlon error: {e}"); return None

    async def try_amazon():
        try:
            await page.goto(f"https://www.amazon.es/s?k={query.replace(' ','+')}",
                            wait_until="domcontentloaded", timeout=18000)
            await page.wait_for_timeout(2000)
            first = await page.query_selector("h2.a-size-mini a.a-link-normal")
            if not first: return None
            href = await first.get_attribute("href")
            url = ("https://www.amazon.es"+href) if href.startswith("/") else href
            await page.goto(url, wait_until="domcontentloaded", timeout=18000)
            await page.wait_for_timeout(2200)
            name_el = await page.query_selector("#productTitle")
            name = (await name_el.inner_text()).strip() if name_el else query
            price_el = await page.query_selector(".a-price .a-offscreen")
            price = (await price_el.inner_text()).strip() if price_el else None
            imgs = []
            html = await page.content()
            m = re.search(r'"colorImages":\{"initial":(\[[^\]]+\])', html)
            if m:
                for entry in json.loads(m.group(1))[:6]:
                    src = entry.get("hiRes") or entry.get("large","")
                    if src and src not in imgs: imgs.append(src)
            if not imgs:
                for img in await page.query_selector_all("#altImages img"):
                    src = re.sub(r'_SL\d+_','_SL1500_', await img.get_attribute("src") or "")
                    if "http" in src and src not in imgs: imgs.append(src)
            specs = {}
            for row in await page.query_selector_all("#productDetails_techSpec_section_1 tr"):
                cells = await row.query_selector_all("td")
                if len(cells) >= 2:
                    specs[(await cells[0].inner_text()).strip()] = (await cells[1].inner_text()).strip()
            return dict(name=name,price=price,url=url,source="Amazon",images=imgs[:6],specs=specs)
        except Exception as e:
            print(f"  Amazon error: {e}"); return None

    async def try_google_images():
        try:
            await page.goto(f"https://www.google.com/search?q={query.replace(' ','+')}+patinete&tbm=isch",
                            wait_until="domcontentloaded", timeout=12000)
            await page.wait_for_timeout(1500)
            imgs = []
            for img in await page.query_selector_all("img[src^='http']"):
                src = await img.get_attribute("src") or ""
                w = int(await img.get_attribute("width") or 0)
                if w > 80 and src not in imgs: imgs.append(src)
                if len(imgs) >= 6: break
            return dict(name=query,price=None,url=f"https://google.com/search?q={query}",
                        source="Google Images",images=imgs,specs={})
        except Exception as e:
            print(f"  Google Images error: {e}"); return None

    for fn in [try_decathlon, try_amazon, try_google_images]:
        result = await fn()
        if result and result.get("images"):
            print(f"  ✓ Scraped from {result['source']}: {len(result['images'])} images")
            return result

    return dict(name=query,price=None,url="#",source="Manual",images=[],specs={})


# ─── GPT-4 VISION ANALYSIS ───────────────────────────────────────────────────
VISION_PROMPT = """
You are an expert 3D modeler and product analyst specializing in electric scooters.
Analyze ALL the provided images of this electric scooter carefully and return a SINGLE
JSON object with PRECISE parameters to reconstruct a faithful 3D model.

Be very precise with colors (use exact hex codes by sampling the images).
Analyze proportions carefully relative to the whole scooter.

Return ONLY valid JSON, no markdown, no explanation. Schema:

{
  "color_body":        "#xxxxxx",   // main chassis/frame color (hex)
  "color_deck":        "#xxxxxx",   // footboard/deck surface color
  "color_accent":      "#xxxxxx",   // accent stripe, logo, LED color
  "color_wheels":      "#xxxxxx",   // wheel/tire color
  "color_handlebar":   "#xxxxxx",   // handlebar grip color
  "color_stem":        "#xxxxxx",   // stem/column color

  "deck_length":    1.0,    // relative length (0.7=short, 1.0=standard, 1.3=long)
  "deck_width":     1.0,    // relative width (0.8=narrow, 1.0=standard, 1.2=wide)
  "deck_height":    1.0,    // deck ground clearance (0.8=low, 1.0=standard, 1.3=high)
  "wheel_radius":   1.0,    // wheel size (0.7=small 6\", 1.0=standard 8-9\", 1.3=large 10-11\")
  "wheel_width":    1.0,    // tire width (0.7=thin, 1.0=standard, 1.4=fat)
  "stem_height":    1.0,    // stem/column height (0.8=short, 1.0=standard, 1.2=tall)
  "handlebar_width":1.0,    // handlebar spread (0.8=narrow, 1.0=standard, 1.3=wide)
  "boot_height":    1.0,    // motor housing height under deck

  "has_fender_front":   true,
  "has_fender_rear":    true,
  "has_led_strip":      true,
  "has_display":        true,
  "has_dual_motor":     false,   // true if rear+front motors visible
  "has_suspension":     false,   // true if suspension forks visible
  "stem_folding":       true,    // true if folding stem visible

  "finish":       "mate",        // "mate" | "gloss" | "chrome" | "matte_rubber"
  "deck_texture": "antislip",    // "antislip" | "carbon" | "smooth" | "rubber"

  "spec_speed_kmh":  25,         // max speed from visible specs or label (null if unknown)
  "spec_range_km":   40,         // range km (null if unknown)
  "spec_power_w":    500,        // motor watts (null if unknown)
  "spec_weight_kg":  15.0,       // weight kg (null if unknown)

  "description": "One sentence describing the scooter's character and design style."
}
"""

async def analyze_with_gpt4_vision(images_b64: list[str], name: str) -> Optional[dict]:
    """Send images to GPT-4 Vision and get structured 3D parameters"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("  ⚠ No OPENAI_API_KEY found in .env")
        return None
    if not OPENAI_OK:
        print("  ⚠ openai package not installed")
        return None
    if not images_b64:
        print("  ⚠ No images to analyze")
        return None

    client = AsyncOpenAI(api_key=api_key)

    # Build message content: text + up to 4 images
    content = [{"type": "text", "text": f"Electric scooter model: {name}\n\n{VISION_PROMPT}"}]
    for b64 in images_b64[:4]:  # GPT-4V handles up to 4 images well
        content.append({
            "type": "image_url",
            "image_url": {"url": b64, "detail": "high"}
        })

    print(f"  → Sending {len(images_b64[:4])} images to GPT-4 Vision...")
    try:
        response = await client.chat.completions.create(
            model="gpt-4o",   # gpt-4o has best vision capabilities
            messages=[{"role": "user", "content": content}],
            max_tokens=1200,
            temperature=0.1,  # low temp for consistent structured output
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        raw = re.sub(r'^```json\s*','', raw); raw = re.sub(r'```$','', raw).strip()
        params = json.loads(raw)
        print(f"  ✓ GPT-4 Vision analysis complete")
        return params
    except json.JSONDecodeError as e:
        print(f"  ✗ JSON parse error: {e}\n  Raw: {raw[:200]}")
        return None
    except Exception as e:
        print(f"  ✗ OpenAI API error: {e}")
        return None


# ─── FALLBACK PARAMS (when OpenAI unavailable) ───────────────────────────────
FALLBACK_PARAMS = {
    "xiaomi":   dict(color_body="#1a1a2e",color_deck="#111122",color_accent="#00e5ff",
                     color_wheels="#1a1a1a",color_handlebar="#0a0a0a",color_stem="#1a1a2e",
                     deck_length=1.0,wheel_radius=0.95,has_led_strip=True,has_display=True,
                     finish="gloss",spec_speed_kmh=25,spec_range_km=55,spec_power_w=700,spec_weight_kg=17.5),
    "segway":   dict(color_body="#f0f0f0",color_deck="#222222",color_accent="#00e5ff",
                     color_wheels="#111111",color_handlebar="#333333",color_stem="#dddddd",
                     deck_length=1.1,wheel_radius=1.05,has_fender_front=True,has_fender_rear=True,
                     finish="gloss",spec_speed_kmh=25,spec_range_km=70,spec_power_w=900,spec_weight_kg=23.7),
    "kaabo":    dict(color_body="#1a0a0a",color_deck="#0a0a0a",color_accent="#ff3c6e",
                     color_wheels="#111111",color_handlebar="#0a0a0a",color_stem="#1a0a0a",
                     deck_length=1.2,wheel_radius=1.1,has_dual_motor=True,has_suspension=True,
                     finish="mate",spec_speed_kmh=65,spec_range_km=80,spec_power_w=2000,spec_weight_kg=27.0),
    "dualtron": dict(color_body="#0a0a0a",color_deck="#111111",color_accent="#a259ff",
                     color_wheels="#0a0a0a",color_handlebar="#0a0a0a",color_stem="#0a0a0a",
                     deck_length=1.3,wheel_radius=1.2,has_dual_motor=True,has_suspension=True,
                     wheel_width=1.4,finish="mate",spec_speed_kmh=95,spec_range_km=120,spec_power_w=5000,spec_weight_kg=52.0),
    "pure":     dict(color_body="#2a2a2a",color_deck="#1a1a1a",color_accent="#ffffff",
                     color_wheels="#222222",color_handlebar="#111111",color_stem="#2a2a2a",
                     deck_length=1.0,wheel_radius=0.9,finish="gloss",
                     spec_speed_kmh=25,spec_range_km=40,spec_power_w=500,spec_weight_kg=16.0),
}

def get_fallback_params(query: str, name: str) -> dict:
    q = (query+" "+name).lower()
    for brand, params in FALLBACK_PARAMS.items():
        if brand in q: return params
    return {}   # empty = frontend uses defaults


# ─── MAIN ENDPOINT ───────────────────────────────────────────────────────────
@app.post("/api/search", response_model=ScooterParams)
async def search_scooter(req: SearchRequest):
    if not PLAYWRIGHT_OK:
        raise HTTPException(503, "Playwright no instalado. Ejecuta: playwright install chromium")

    query = req.query.strip()
    if len(query) < 3:
        raise HTTPException(400, "Búsqueda demasiado corta")

    # ── 1. SCRAPE ──────────────────────────────────────────────────────────────
    print(f"\n🔍 Searching: {query}")
    scraped = {}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--no-sandbox","--disable-dev-shm-usage"])
        ctx = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0",
            viewport={"width":1366,"height":768}, locale="es-ES")
        await ctx.route("**/*.{mp4,mp3,woff,woff2,pdf,zip}", lambda r: r.abort())
        page = await ctx.new_page()
        scraped = await scrape_product(page, query)
        await browser.close()

    # ── 2. DOWNLOAD IMAGES TO B64 ─────────────────────────────────────────────
    print(f"📸 Downloading {len(scraped.get('images',[]))} images...")
    b64_tasks = [url_to_b64(u) for u in scraped.get("images",[])[:req.max_images]]
    b64_results = await asyncio.gather(*b64_tasks)
    images_b64 = [b for b in b64_results if b]
    print(f"   → {len(images_b64)} images converted to base64")

    # ── 3. GPT-4 VISION ANALYSIS ──────────────────────────────────────────────
    name = scraped.get("name", query)
    brand, model = extract_brand_model(name, query)

    vision_params = await analyze_with_gpt4_vision(images_b64, name)

    if not vision_params:
        # Fallback: use hardcoded params for known brands
        print("  Using fallback params...")
        vision_params = get_fallback_params(query, name)

    # ── 4. BUILD RESPONSE ─────────────────────────────────────────────────────
    base = dict(
        brand=brand, model=model, name=name,
        price=scraped.get("price"),
        source_url=scraped.get("url","#"),
        source_name=scraped.get("source","Web"),
        images=scraped.get("images",[]),
        images_b64=images_b64,
        description=vision_params.get("description"),
    )

    # Extract numeric specs from scraped specs if GPT didn't find them
    raw_specs = scraped.get("specs", {})
    if not vision_params.get("spec_speed_kmh"):
        for v in raw_specs.values():
            m = re.search(r'(\d+)\s*km/h', str(v))
            if m: vision_params["spec_speed_kmh"] = int(m.group(1)); break
    if not vision_params.get("spec_range_km"):
        for v in raw_specs.values():
            m = re.search(r'^(\d+)\s*km$', str(v).strip())
            if m: vision_params["spec_range_km"] = int(m.group(1)); break

    return ScooterParams(**{**base, **vision_params})


# ─── LOCAL SQL DB ENDPOINTS ───────────────────────────────────────────────────
# El frontend (localStorage) sigue siendo la fuente de verdad inmediata para
# la UI, pero cada login/registro/logout, cada cambio de cesta y cada pedido
# se refleja aquí, en `veltrix.db`, para que al volver a iniciar sesión
# (incluso desde otro navegador) el estado se recupere sin inconsistencias.

@app.post("/api/db/session")
async def db_session(ev: SessionEvent):
    conn = get_db()
    with _db_lock:
        if ev.action in ("login", "register", "resume"):
            conn.execute("""
                INSERT INTO users(email,nombre,apellidos,phone,gender,dob,newsletter,promos,third_party,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(email) DO UPDATE SET
                    nombre=excluded.nombre, apellidos=excluded.apellidos, phone=excluded.phone,
                    gender=excluded.gender, dob=excluded.dob, newsletter=excluded.newsletter,
                    promos=excluded.promos, third_party=excluded.third_party, updated_at=excluded.updated_at
            """, (ev.email, ev.nombre, ev.apellidos, ev.phone, ev.gender, ev.dob,
                  int(bool(ev.newsletter)), int(bool(ev.promos)), int(bool(ev.thirdParty)),
                  now_iso(), now_iso()))
        conn.execute("INSERT INTO sessions(email,action,created_at) VALUES(?,?,?)",
                     (ev.email, ev.action, now_iso()))
        conn.commit()
    conn.close()
    return {"ok": True}

@app.post("/api/db/cart/sync")
async def db_cart_sync(payload: CartSync):
    """Reemplaza la cesta guardada de este usuario por la lista recibida.
    Cualquier línea previa que ya no esté en `items` se elimina de SQL."""
    conn = get_db()
    with _db_lock:
        conn.execute("DELETE FROM cart_items WHERE email=?", (payload.email,))
        for it in payload.items:
            conn.execute("""
                INSERT INTO cart_items(id,email,icon,name,meta,price,original_price,type,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?)
            """, (it.id, payload.email, it.icon, it.name, it.meta, it.price,
                  it.originalPrice if it.originalPrice is not None else it.price,
                  it.type, now_iso()))
        conn.commit()
    conn.close()
    return {"ok": True, "count": len(payload.items)}

@app.get("/api/db/cart/{email}")
async def db_cart_get(email: str):
    conn = get_db()
    rows = conn.execute("SELECT * FROM cart_items WHERE email=?", (email,)).fetchall()
    conn.close()
    return {"items": [dict(r) for r in rows]}

@app.delete("/api/db/cart/{email}")
async def db_cart_clear(email: str):
    conn = get_db()
    with _db_lock:
        conn.execute("DELETE FROM cart_items WHERE email=?", (email,))
        conn.commit()
    conn.close()
    return {"ok": True}

@app.post("/api/db/orders")
async def db_order_create(payload: OrderIn):
    conn = get_db()
    with _db_lock:
        conn.execute("""
            INSERT OR REPLACE INTO orders
            (order_number,email,total,shipping_method,shipping_cost,shipping_free,payment_method,items_json,created_at)
            VALUES(?,?,?,?,?,?,?,?,?)
        """, (payload.order_number, payload.email, payload.total, payload.shipping_method,
              0, 1, payload.payment_method, json.dumps(payload.items), now_iso()))
        # El pedido queda registrado -> la cesta de ese usuario se vacía en SQL también
        conn.execute("DELETE FROM cart_items WHERE email=?", (payload.email,))
        # Notifica al panel de admin de la nueva compra
        n_items = len(payload.items) if isinstance(payload.items, list) else 0
        items_label = f"{n_items} artículo(s)" if n_items != 1 else (
            payload.items[0].get("name", "1 artículo") if isinstance(payload.items[0], dict) else "1 artículo"
        )
        conn.execute(
            "INSERT INTO notifications(id,type,title,detail,read,created_at) VALUES (?,?,?,?,0,?)",
            (f"n-{secrets.token_hex(6)}", "compra", f"Nueva compra #{payload.order_number}",
             f"Total €{payload.total:,.0f} — {items_label} — {payload.email}", now_iso())
        )
        conn.commit()
    conn.close()
    return {"ok": True}

@app.get("/api/db/orders/{email}")
async def db_orders_list(email: str):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM orders WHERE email=? ORDER BY created_at DESC", (email,)
    ).fetchall()
    conn.close()
    return {"orders": [dict(r) for r in rows]}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "playwright": PLAYWRIGHT_OK,
        "openai": OPENAI_OK and bool(os.getenv("OPENAI_API_KEY")),
        "message": "VELTRIX 3D API v2.0 — GPT-4 Vision pipeline"
    }


# ─── ADMIN AUTH ────────────────────────────────────────────────────────────
# Login por contraseña -> token de sesión guardado en SQL con caducidad.
# Bloqueo por fuerza bruta: máx. ADMIN_MAX_ATTEMPTS fallos en la ventana
# ADMIN_LOCKOUT_WINDOW_SECONDS antes de rechazar nuevos intentos.

def require_admin(x_admin_token: Optional[str] = Header(None)):
    """Dependencia FastAPI: valida el token de sesión de admin en cada request protegida."""
    if not x_admin_token:
        raise HTTPException(401, "Falta el token de administrador")
    conn = get_db()
    row = conn.execute("SELECT * FROM admin_sessions WHERE token=?", (x_admin_token,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(401, "Sesión de administrador no válida")
    if row["expires_at"] < now_iso():
        with _db_lock:
            conn.execute("DELETE FROM admin_sessions WHERE token=?", (x_admin_token,))
            conn.commit()
        conn.close()
        raise HTTPException(401, "Sesión de administrador caducada")
    conn.close()
    return True

@app.post("/api/admin/login")
async def admin_login(payload: AdminLoginRequest):
    conn = get_db()
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=ADMIN_LOCKOUT_WINDOW_SECONDS)).isoformat()
    recent_fails = conn.execute(
        "SELECT COUNT(*) c FROM admin_login_attempts WHERE success=0 AND created_at>?", (cutoff,)
    ).fetchone()["c"]
    if recent_fails >= ADMIN_MAX_ATTEMPTS:
        conn.close()
        raise HTTPException(429, f"Demasiados intentos fallidos. Espera unos minutos antes de reintentar.")

    candidate = hash_password(payload.password)
    ok = hmac.compare_digest(candidate, ADMIN_PASSWORD_HASH)

    with _db_lock:
        conn.execute("INSERT INTO admin_login_attempts(success,created_at) VALUES(?,?)",
                     (int(ok), now_iso()))
        if not ok:
            conn.commit()
            conn.close()
            raise HTTPException(401, "Contraseña incorrecta")

        token = secrets.token_hex(32)
        expires_at = (datetime.now(timezone.utc) + timedelta(minutes=ADMIN_SESSION_MINUTES)).isoformat()
        conn.execute("INSERT INTO admin_sessions(token,created_at,expires_at) VALUES(?,?,?)",
                     (token, now_iso(), expires_at))
        # Sesión válida -> limpiamos el contador de fallos recientes
        conn.execute("DELETE FROM admin_login_attempts WHERE success=0")
        conn.commit()
    conn.close()
    return {"ok": True, "token": token, "expires_at": expires_at}

@app.post("/api/admin/logout")
async def admin_logout(x_admin_token: Optional[str] = Header(None)):
    if x_admin_token:
        conn = get_db()
        with _db_lock:
            conn.execute("DELETE FROM admin_sessions WHERE token=?", (x_admin_token,))
            conn.commit()
        conn.close()
    return {"ok": True}

@app.get("/api/admin/verify")
async def admin_verify(_=Depends(require_admin)):
    """El frontend lo usa para comprobar si el token guardado sigue siendo válido."""
    return {"ok": True}


# ─── AUTENTICACIÓN DE USUARIOS (registro / login / recuperar contraseña) ────
# Las contraseñas se guardan siempre hasheadas (PBKDF2-HMAC-SHA256 + sal por
# usuario), nunca en texto plano. El email de recuperación se envía de verdad
# por SMTP (ver configuración de IONOS más arriba) si SMTP_USER/SMTP_PASSWORD
# están definidos; si no, queda en modo demo (solo se imprime en consola).

def user_row_to_profile(row) -> dict:
    return {
        "email": row["email"], "nombre": row["nombre"] or "", "apellidos": row["apellidos"] or "",
        "phone": row["phone"] or "", "gender": row["gender"] or "", "dob": row["dob"] or "",
        "newsletter": bool(row["newsletter"]), "promos": bool(row["promos"]),
        "thirdParty": bool(row["third_party"]),
    }

@app.post("/api/auth/register")
async def auth_register(payload: RegisterRequest):
    if len(payload.password) < 8:
        raise HTTPException(400, "La contraseña debe tener al menos 8 caracteres")
    email = payload.email.strip().lower()
    conn = get_db()
    existing = conn.execute("SELECT password_hash FROM users WHERE email=?", (email,)).fetchone()
    if existing and existing["password_hash"]:
        conn.close()
        raise HTTPException(409, "Este email ya está registrado")

    salt = secrets.token_hex(16)
    pw_hash = hash_user_password(payload.password, salt)
    with _db_lock:
        conn.execute("""
            INSERT INTO users(email,nombre,apellidos,phone,gender,dob,newsletter,promos,third_party,
                               password_hash,password_salt,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(email) DO UPDATE SET
                nombre=excluded.nombre, apellidos=excluded.apellidos, phone=excluded.phone,
                gender=excluded.gender, dob=excluded.dob, newsletter=excluded.newsletter,
                promos=excluded.promos, third_party=excluded.third_party,
                password_hash=excluded.password_hash, password_salt=excluded.password_salt,
                updated_at=excluded.updated_at
        """, (email, payload.nombre, payload.apellidos, payload.phone, payload.gender, payload.dob,
              int(payload.newsletter), int(payload.promos), int(payload.thirdParty),
              pw_hash, salt, now_iso(), now_iso()))
        conn.commit()
    row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    conn.close()
    return {"ok": True, "user": user_row_to_profile(row)}

@app.post("/api/auth/login")
async def auth_login(payload: LoginRequest):
    email = payload.email.strip().lower()
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    conn.close()
    if not row or not row["password_hash"]:
        raise HTTPException(401, "Email o contraseña incorrectos")
    candidate = hash_user_password(payload.password, row["password_salt"] or "")
    if not hmac.compare_digest(candidate, row["password_hash"]):
        raise HTTPException(401, "Email o contraseña incorrectos")
    return {"ok": True, "user": user_row_to_profile(row)}

@app.post("/api/auth/forgot-password")
async def auth_forgot_password(payload: ForgotPasswordRequest):
    email = payload.email.strip().lower()
    generic = {"ok": True, "message": "Si el email está registrado, recibirás un enlace de recuperación en breve."}

    conn = get_db()
    row = conn.execute("SELECT email FROM users WHERE email=? AND password_hash IS NOT NULL", (email,)).fetchone()
    if not row:
        conn.close()
        return generic  # no revelamos si el email existe o no (evita enumeración de usuarios)

    token = secrets.token_urlsafe(32)
    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
    with _db_lock:
        conn.execute("INSERT INTO password_resets(token,email,created_at,expires_at,used) VALUES(?,?,?,?,0)",
                     (token, email, now_iso(), expires_at))
        conn.commit()
    conn.close()

    reset_link = f"{FRONTEND_URL}#reset-password?token={token}"
    html, text = build_reset_email(reset_link)
    sent = await asyncio.to_thread(send_email_sync, email, "Restablece tu contraseña — VELTRIX", html, text)
    generic["emailSent"] = sent  # el frontend puede usarlo para avisar si SMTP no está configurado
    return generic

@app.post("/api/auth/reset-password")
async def auth_reset_password(payload: ResetPasswordRequest):
    if len(payload.password) < 8:
        raise HTTPException(400, "La contraseña debe tener al menos 8 caracteres")
    conn = get_db()
    row = conn.execute("SELECT * FROM password_resets WHERE token=?", (payload.token,)).fetchone()
    if not row or row["used"] or row["expires_at"] < now_iso():
        conn.close()
        raise HTTPException(400, "El enlace no es válido o ha caducado. Solicita uno nuevo.")

    salt = secrets.token_hex(16)
    pw_hash = hash_user_password(payload.password, salt)
    with _db_lock:
        conn.execute("UPDATE users SET password_hash=?, password_salt=?, updated_at=? WHERE email=?",
                     (pw_hash, salt, now_iso(), row["email"]))
        conn.execute("UPDATE password_resets SET used=1 WHERE token=?", (payload.token,))
        conn.commit()
    conn.close()
    return {"ok": True, "email": row["email"]}


# ─── PRODUCTOS (catálogo) ───────────────────────────────────────────────────
def product_row_to_dict(row) -> dict:
    return {
        "id": row["id"], "icon": row["icon"], "category": row["category"],
        "name": row["name"], "tag": row["tag"], "desc": row["description"],
        "price": row["price"], "origPrice": row["orig_price"],
        "badge": row["badge"] or "", "badgeLabel": row["badge_label"] or "",
        "specs": json.loads(row["specs_json"] or "[]"),
    }

@app.get("/api/products")
async def list_products():
    """Público: el catálogo lo puede ver cualquier visitante de la tienda."""
    conn = get_db()
    rows = conn.execute("SELECT * FROM products ORDER BY created_at").fetchall()
    conn.close()
    return {"products": [product_row_to_dict(r) for r in rows]}

@app.post("/api/admin/products")
async def create_product(p: ProductIn, _=Depends(require_admin)):
    conn = get_db()
    slug = re.sub(r"[^a-z0-9]+", "-", p.name.lower()).strip("-") or "producto"
    pid = f"p-{slug}-{secrets.token_hex(2)}"
    with _db_lock:
        conn.execute("""
            INSERT INTO products(id,icon,category,name,tag,description,price,orig_price,badge,badge_label,specs_json,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (pid, p.icon, p.category, p.name, p.tag, p.description, p.price, p.origPrice,
              p.badge, p.badgeLabel, json.dumps(p.specs), now_iso(), now_iso()))
        conn.commit()
    row = conn.execute("SELECT * FROM products WHERE id=?", (pid,)).fetchone()
    conn.close()
    return product_row_to_dict(row)

@app.put("/api/admin/products/{product_id}")
async def update_product(product_id: str, p: ProductIn, _=Depends(require_admin)):
    conn = get_db()
    exists = conn.execute("SELECT id FROM products WHERE id=?", (product_id,)).fetchone()
    if not exists:
        conn.close()
        raise HTTPException(404, "Producto no encontrado")
    with _db_lock:
        conn.execute("""
            UPDATE products SET icon=?,category=?,name=?,tag=?,description=?,price=?,orig_price=?,
                                 badge=?,badge_label=?,specs_json=?,updated_at=?
            WHERE id=?
        """, (p.icon, p.category, p.name, p.tag, p.description, p.price, p.origPrice,
              p.badge, p.badgeLabel, json.dumps(p.specs), now_iso(), product_id))
        conn.commit()
    row = conn.execute("SELECT * FROM products WHERE id=?", (product_id,)).fetchone()
    conn.close()
    return product_row_to_dict(row)

@app.delete("/api/admin/products/{product_id}")
async def delete_product(product_id: str, _=Depends(require_admin)):
    conn = get_db()
    with _db_lock:
        conn.execute("DELETE FROM products WHERE id=?", (product_id,))
        conn.commit()
    conn.close()
    return {"ok": True}


# ─── NOTIFICACIONES (compras / incidencias / devoluciones) ─────────────────
@app.post("/api/notifications")
async def create_notification(n: NotificationIn):
    """Público: lo dispara la propia tienda (compra, formulario de soporte, o el chatbot)."""
    if n.type not in ("compra", "incidencia", "devolucion"):
        raise HTTPException(400, "Tipo de notificación no válido")
    conn = get_db()
    nid = f"n-{secrets.token_hex(6)}"
    with _db_lock:
        conn.execute(
            "INSERT INTO notifications(id,type,title,detail,read,created_at) VALUES (?,?,?,?,0,?)",
            (nid, n.type, n.title, n.detail, now_iso())
        )
        conn.commit()
    conn.close()
    return {"ok": True, "id": nid}

@app.get("/api/admin/notifications")
async def list_notifications(_=Depends(require_admin)):
    conn = get_db()
    rows = conn.execute("SELECT * FROM notifications ORDER BY created_at DESC").fetchall()
    conn.close()
    return {"notifications": [dict(r) for r in rows]}

@app.patch("/api/admin/notifications/{notification_id}/read")
async def mark_notification_read(notification_id: str, _=Depends(require_admin)):
    conn = get_db()
    with _db_lock:
        conn.execute("UPDATE notifications SET read=1 WHERE id=?", (notification_id,))
        conn.commit()
    conn.close()
    return {"ok": True}

@app.post("/api/admin/notifications/read-all")
async def mark_all_notifications_read(_=Depends(require_admin)):
    conn = get_db()
    with _db_lock:
        conn.execute("UPDATE notifications SET read=1")
        conn.commit()
    conn.close()
    return {"ok": True}

@app.delete("/api/admin/notifications/{notification_id}")
async def delete_notification(notification_id: str, _=Depends(require_admin)):
    conn = get_db()
    with _db_lock:
        conn.execute("DELETE FROM notifications WHERE id=?", (notification_id,))
        conn.commit()
    conn.close()
    return {"ok": True}