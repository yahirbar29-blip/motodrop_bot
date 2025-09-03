import os, re, time, logging, requests
from datetime import datetime
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

# OCR
import pytesseract
import cv2
import numpy as np

# ---------------- CONFIG ----------------
BOT_TOKEN = "8173697274:AAFdmIu6DR0HlXh3e8-6WyLWxnPY9LwUfI8"  # ⚠️ cámbialo por tu token
CHIME_WEBHOOK = os.environ.get("CHIME_WEBHOOK_URL") or "AQUI_TU_WEBHOOK_DE_CHIME"

# Ruta Tesseract (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Debug OCR
DEBUG_OCR = True  # guarda imágenes y prints

# ---------------- CATÁLOGO LIMPIO (sin instrucciones dentro) ----------------
TIPOS_LABEL = {
    "A": "Paquete mal punteado",
    "B": "Paquete con contraseña",
    "C": "Cursor se mueve",
    "D": "Cliente sale por su paquete",
    "E": "Paquete con el guardia de vigilancia",
}
# Tipos que requieren “¿Quién recibe?”
TIPOS_REQUIERE_RECIBE = {"B", "E"}

# Regex
RUTA_RE = re.compile(r"\b(CV|V|NH)(\d+)\b", re.IGNORECASE)

# Memoria simple (24h)
ruta_session: dict[int, tuple[str, float]] = {}
# Pendientes (para pedir “Recibe”)
pending: dict[int, dict] = {}

WELCOME = (
    "👋 Hola, soy el bot de **REPORTES-IA**.\n\n"
    "¿Qué ruta traes hoy?\n"
    "👉 Ejemplo: `mi ruta es CV159`\n\n"
    "Atajos (puedes combinarlos con +, ej. `A+B`):\n"
    "A = Mal punteado\n"
    "B = Contraseña (te pediré quién recibe; si es titular, escribe *Titular*)\n"
    "C = Cursor se mueve\n"
    "D = Cliente sale por su paquete\n"
    "E = Guardia (te pediré nombre del guardia)\n\n"
    "Luego envía: `A TBM123456` o manda **foto** con caption `A` y yo intento leer el TBM."
)

# ---------------- HELPERS ----------------
def enviar_texto_chime(texto: str):
    if not CHIME_WEBHOOK or "http" not in CHIME_WEBHOOK:
        print("⚠️ CHIME_WEBHOOK_URL no configurado")
        return
    try:
        r = requests.post(CHIME_WEBHOOK, json={"Content": texto}, timeout=10)
        if r.status_code != 200:
            print(f"❌ Chime respondió {r.status_code}: {r.text[:200]}")
        else:
            print("✅ Enviado a Chime OK")
    except Exception as e:
        print(f"Error enviando a Chime: {e}")

def normalize_tbm(s: str) -> str:
    s = s.upper().replace(" ", "").replace("-", "").replace(":", "").replace(".", "").replace("_", "")
    if not s.startswith("TBM"):
        s = "TBM" + s
    return s

def find_ruta(text: str):
    m = RUTA_RE.search(text or "")
    return (m.group(1).upper() + m.group(2)) if m else None

def parse_tipos_codes(text: str) -> list[str]:
    """Detecta A/B/C/D/E como tokens o combos 'A+B', evitando letras dentro de TBM/RUTA."""
    if not text:
        return []
    t = text.upper()
    # Borra TBM y RUTA para que sus letras no interfieran
    t = re.sub(r"\bTBM[0-9 \-:_]*\b", " ", t)
    t = RUTA_RE.sub(" ", t)
    codes: list[str] = []
    # Combos A+B (+C...)
    for combo in re.findall(r'\b[A-E](?:\s*\+\s*[A-E])+\b', t):
        for c in re.findall(r'[A-E]', combo):
            if c not in codes:
                codes.append(c)
    t = re.sub(r'\b[A-E](?:\s*\+\s*[A-E])+\b', ' ', t)
    # Sueltos
    for c in re.findall(r'(?<![A-Z0-9])[A-E](?![A-Z0-9])', t):
        if c not in codes:
            codes.append(c)
    return codes

def codes_to_labels(codes: list[str]) -> list[str]:
    return [TIPOS_LABEL[c] for c in codes if c in TIPOS_LABEL]

def parse_tbms_text(text: str) -> list[str]:
    if not text:
        return []
    tbms = re.findall(r"\bTBM\s*([0-9]{6,18})\b", text, flags=re.IGNORECASE)
    out = [normalize_tbm("TBM" + x) for x in tbms]
    # dedup
    return list(dict.fromkeys(out))

# ---------------- OCR: mitad derecha con varias franjas ----------------
def ocr_extract_tbms(image_path: str) -> list[str]:
    """
    Extrae TODOS los TBM buscando únicamente en la MITAD DERECHA,
    probando franjas (centro, medio-bajo, abajo y full derecha).
    - Localiza 'TBM' con image_to_data y, para cada uno, lee dígitos a la derecha (PSM 7).
    - Además aplica regex global como respaldo.
    """
    img = cv2.imread(image_path)
    if img is None:
        return []

    h, w = img.shape[:2]
    x0 = int(w * 0.50)                 # mitad -> derecha
    right_half = img[:, x0:w].copy()    # solo lado derecho

    bands = [
        ("mid",        0.35, 0.65),
        ("mid_low",    0.50, 0.85),
        ("bottom",     0.70, 1.00),
        ("right_full", 0.00, 1.00),    # fallback
    ]

    def preprocess(bgr):
        gray  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
        sharp = cv2.addWeighted(clahe, 1.6, cv2.GaussianBlur(clahe, (0,0), 1.0), -0.6, 0)
        scale = 3.0
        return cv2.resize(sharp, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    found = []

    for tag, y0p, y1p in bands:
        y0b = int(h * y0p)
        y1b = int(h * y1p)
        roi = right_half[y0b:y1b, :]

        sharp = preprocess(roi)
        _, bin_ = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, inv  = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # A) localizar TBM (en binario normal)
        data = pytesseract.image_to_data(
            bin_, lang="eng",
            config="--oem 1 --psm 6 -c tessedit_char_whitelist=TBM0123456789",
            output_type=pytesseract.Output.DICT
        )

        for i in range(len(data["text"])):
            token = (data["text"][i] or "").strip()
            if not token:
                continue
            if re.fullmatch(r"T\s*B\s*M", token, flags=re.IGNORECASE):
                x, y = data["left"][i], data["top"][i]
                wbox, hbox = data["width"][i], data["height"][i]
                xr = x + wbox

                # Derecha de 'TBM' para leer SOLO dígitos
                pad_y = int(hbox * 0.5)
                pad_x = int(wbox * 0.6)
                x1 = max(0, xr - int(wbox * 0.1))
                y1 = max(0, y - pad_y)
                x2 = min(bin_.shape[1], xr + wbox * 8 + pad_x)
                y2 = min(bin_.shape[0], y + hbox + pad_y)

                sub_bin = bin_[int(y1):int(y2), int(x1):int(x2)]
                sub_inv = inv[int(y1):int(y2), int(x1):int(x2)]

                cfg_num = "--oem 1 --psm 7 -c tessedit_char_whitelist=0123456789"
                dig1 = pytesseract.image_to_string(sub_bin, lang="eng", config=cfg_num)
                dig2 = pytesseract.image_to_string(sub_inv, lang="eng", config=cfg_num)

                digits = re.findall(r"[0-9]+", dig1 + " " + dig2)
                if digits:
                    candidate = "".join(digits)
                    if len(candidate) >= 6:
                        found.append("TBM" + candidate)

        # B) respaldo: regex global sobre texto completo de la franja
        cfg_all = "--oem 1 --psm 6 -c tessedit_char_whitelist=TBM0123456789"
        txt = (pytesseract.image_to_string(bin_, lang="eng", config=cfg_all) + "\n" +
               pytesseract.image_to_string(inv,  lang="eng", config=cfg_all))
        txt = re.sub(r"\bIBM", "TBM", txt, flags=re.IGNORECASE)  # corrección común
        extra = re.findall(r"\bTBM[ \-:_]*([0-9]{6,18})\b", txt, flags=re.IGNORECASE)
        found.extend("TBM" + e for e in extra)

        if DEBUG_OCR:
            os.makedirs("debug", exist_ok=True)
            cv2.imwrite(f"debug/roi_{tag}.png", roi)

    # Normaliza + dedup
    cleaned = []
    for tbm in found:
        t = normalize_tbm(tbm)
        if t not in cleaned:
            cleaned.append(t)

    if DEBUG_OCR:
        print("TBMs detectados (mitad derecha):", cleaned)

    return cleaned

# ---------------- HANDLERS ----------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME, parse_mode="Markdown")

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    uid = update.effective_user.id

    # ¿Estamos esperando "recibe"?
    if uid in pending and pending[uid].get("awaiting") == "recibe":
        recibe = text.strip()
        if not recibe:
            await update.message.reply_text(
                "❓ ¿Quién recibe? (si es titular escribe *Titular*).",
                parse_mode="Markdown"
            )
            return
        data = pending.pop(uid)
        await send_report(update, data["tipos_lbl"], data["tbms"], data["ruta"], recibe=recibe)
        return

    # Guardar ruta
    ruta = find_ruta(text)
    if ruta:
        ruta_session[uid] = (ruta, time.time() + 24*3600)
        await update.message.reply_text(f"✅ Ruta guardada: {ruta} (24h)")
        return

    # Necesitamos ruta
    if uid not in ruta_session or ruta_session[uid][1] <= time.time():
        await update.message.reply_text(WELCOME, parse_mode="Markdown")
        return
    ruta = ruta_session[uid][0]

    # Parse tipos + TBMs del texto
    tipos_codes = parse_tipos_codes(text)
    tbms = parse_tbms_text(text)

    if not tipos_codes:
        await update.message.reply_text("❌ Falta el **tipo** (A/B/C/D/E). Ej.: `A TBM123456`", parse_mode="Markdown")
        return
    if not tbms:
        await update.message.reply_text("❌ Falta **TBM**. Ej.: `A TBM123456`", parse_mode="Markdown")
        return

    tipos_lbl = codes_to_labels(tipos_codes)

    # ¿Trae “recibe:” en la misma línea?
    mrec = re.search(r"(?i)\brecibe\s*[:\-]?\s*(.+)$", text)
    if any(c in TIPOS_REQUIERE_RECIBE for c in tipos_codes) and not mrec:
        # Guardar pendiente y pedirlo
        pending[uid] = {
            "tipos_lbl": tipos_lbl,
            "tbms": tbms,
            "ruta": ruta,
            "awaiting": "recibe"
        }
        await update.message.reply_text(
            "❓ ¿Quién recibe? (si es titular escribe *Titular*).",
            parse_mode="Markdown"
        )
        return

    recibe = mrec.group(1).strip() if mrec else None
    await send_report(update, tipos_lbl, tbms, ruta, recibe=recibe)

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    caption = (update.message.caption or "").strip()
    uid = update.effective_user.id

    # Necesitamos ruta
    if uid not in ruta_session or ruta_session[uid][1] <= time.time():
        await update.message.reply_text("❌ No tengo tu ruta. Dime: `mi ruta es CV###`", parse_mode="Markdown")
        return
    ruta = ruta_session[uid][0]

    tipos_codes = parse_tipos_codes(caption)
    if not tipos_codes:
        await update.message.reply_text("❌ En el caption faltó el **tipo** (A/B/C/D/E). Ej.: `A` o `A+B`", parse_mode="Markdown")
        return
    tipos_lbl = codes_to_labels(tipos_codes)

    # TBM: primero intenta en caption…
    tbms = parse_tbms_text(caption)

    # …si no hay, descarga la foto y OCR
    if not tbms:
        os.makedirs("evidencia", exist_ok=True)
        photo = update.message.photo[-1]
        f = await photo.get_file()
        local_path = f"evidencia/{int(time.time())}_{uid}.jpg"
        await f.download_to_drive(local_path)
        try:
            tbms = ocr_extract_tbms(local_path)
        except Exception:
            logging.exception("OCR error")
            tbms = []

    if not tbms:
        await update.message.reply_text("❌ No detecté **TBM** en caption ni en la foto. Añádelo: `A TBM123456`.", parse_mode="Markdown")
        return

    # ¿Trae “recibe:” en el caption?
    mrec = re.search(r"(?i)\brecibe\s*[:\-]?\s*(.+)$", caption)
    if any(c in TIPOS_REQUIERE_RECIBE for c in tipos_codes) and not mrec:
        pending[uid] = {
            "tipos_lbl": tipos_lbl,
            "tbms": tbms,
            "ruta": ruta,
            "awaiting": "recibe"
        }
        await update.message.reply_text(
            "❓ ¿Quién recibe? (si es titular escribe *Titular*).",
            parse_mode="Markdown"
        )
        return

    recibe = mrec.group(1).strip() if mrec else None
    await send_report(update, tipos_lbl, tbms, ruta, recibe=recibe)

async def send_report(update: Update, tipos_lbl: list[str], tbms: list[str], ruta: str, recibe: str | None = None):
    texto = (
        "📦 **REPORTE DE RUTA**\n"
        f"• **Tipo:** {' + '.join(tipos_lbl)}\n"
        f"• **TBM:**\n" + "\n".join([f"   - {t}" for t in tbms]) + "\n"
        f"• **Ruta:** {ruta}\n" +
        (f"• **Recibe:** {recibe}\n" if recibe else "")
    )
    enviar_texto_chime(texto)
    await update.message.reply_text("✅ Reporte enviado a Chime.\n\n" + texto, parse_mode="Markdown")

# ---------------- MAIN ----------------
def main():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    print("🤖 Bot iniciado...")
    app.run_polling()

if __name__ == "__main__":
    main()
