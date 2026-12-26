from flask import Flask, render_template, request, jsonify, send_from_directory, session
import base64
from functools import wraps
import hashlib
import json
import os
import random
import secrets
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone
import cv2
import numpy as np
from PIL import Image
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from ai_engine import WildlifeAIEngine, TARGET_CLASSES, CLASS_VI_MAP
from evaluator import evaluate_dataset, parse_yolo_txt_labels, normalize_gt_label

def _load_or_create_secret_key(root_path: str) -> str:
    env_key = (os.environ.get("FLASK_SECRET_KEY") or "").strip()
    if env_key:
        return env_key
    key_file = os.path.join(root_path, ".flask_secret_key")
    try:
        if os.path.isfile(key_file):
            stored = Path(key_file).read_text(encoding="utf-8").strip()
            if len(stored) >= 32:
                return stored
        generated = secrets.token_hex(32)
        Path(key_file).write_text(generated, encoding="utf-8")
        return generated
    except OSError:
        return secrets.token_hex(32)


app = Flask(__name__)
app.secret_key = _load_or_create_secret_key(app.root_path)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTS = {".webm", ".mp4", ".mov", ".avi", ".mkv"}
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac", ".webm"}

# Danh sách email Admin được phép truy cập /scan và /evaluate (còn lại đều là Guest)
ADMIN_EMAILS = {
    e.strip().lower()
    for e in os.environ.get("ADMIN_EMAILS", "trancongvinh601@gmail.com").split(",")
    if e.strip()
}
FIREBASE_PROJECT_ID = "test-7a841"
_FIREBASE_AUTH_REQUEST = google_requests.Request()


def _verify_firebase_id_token(id_token: str) -> Optional[dict]:
    """Cryptographically verify a Firebase Auth ID token using Google's X.509 certificates (RS256)."""
    if not id_token or id_token.count(".") != 2:
        return None
    try:
        claims = google_id_token.verify_firebase_token(
            id_token,
            _FIREBASE_AUTH_REQUEST,
            audience=FIREBASE_PROJECT_ID,
            clock_skew_in_seconds=10,
        )
        if not claims:
            return None
        if claims.get("aud") != FIREBASE_PROJECT_ID:
            return None
        if claims.get("iss") != f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}":
            return None
        if not claims.get("sub"):
            return None
        return claims
    except Exception:
        return None


def _is_admin_email(email: Optional[str]) -> bool:
    return bool(email and email.strip().lower() in ADMIN_EMAILS)


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("is_admin"):
            return jsonify({"error": "Chỉ Kiểm lâm / Quản trị viên mới có quyền thực hiện thao tác này."}), 403
        return fn(*args, **kwargs)
    return wrapper


def admin_page_required(page_label: str = ""):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not session.get("is_admin"):
                return render_template("forbidden.html", page_label=page_label), 403
            return fn(*args, **kwargs)
        return wrapper
    return decorator

# Unified High-Accuracy AI Engine (YOLO26n manhnd + YOLOv8 best + CLAHE + local CLIP ViT-B-32)
ai_engine = WildlifeAIEngine(app.root_path)


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Dashboard/event storage
DETECTIONS_DIR = os.path.join(app.root_path, "static", "detections")
DETECTIONS_IMG_DIR = os.path.join(DETECTIONS_DIR, "images")
DETECTIONS_VIDEO_DIR = os.path.join(DETECTIONS_DIR, "videos")
DB_PATH = os.path.join(app.root_path, "detections.db")
GAMEMAKER_DIR = os.path.join(app.root_path, "templates", "TeTe_game")

for folder in (DETECTIONS_DIR, DETECTIONS_IMG_DIR, DETECTIONS_VIDEO_DIR):
    os.makedirs(folder, exist_ok=True)


def _db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db():
    with _db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                probability REAL,
                source TEXT,
                created_at TEXT NOT NULL,
                image_path TEXT,
                video_path TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedbacks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT,
                role TEXT,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS visits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ip_address TEXT,
                user_agent TEXT,
                browser TEXT,
                os_name TEXT,
                device_type TEXT,
                page_path TEXT,
                page_name TEXT,
                referrer TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                google_email TEXT UNIQUE NOT NULL,
                display_name TEXT,
                role TEXT NOT NULL,
                ranger_code TEXT UNIQUE,
                ranger_username TEXT UNIQUE,
                ranger_password_hash TEXT,
                local_username TEXT,
                local_password_hash TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(user_accounts)").fetchall()}
        if "local_username" not in cols:
            conn.execute("ALTER TABLE user_accounts ADD COLUMN local_username TEXT")
        if "local_password_hash" not in cols:
            conn.execute("ALTER TABLE user_accounts ADD COLUMN local_password_hash TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_user_accounts_local_username ON user_accounts(local_username)"
        )


def _hash_password(raw_password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", raw_password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${dk}"


def _verify_password(raw_password: str, stored_hash: Optional[str]) -> bool:
    if not raw_password or not stored_hash or "$" not in stored_hash:
        return False
    salt, expected_dk = stored_hash.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", raw_password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return secrets.compare_digest(dk, expected_dk)


def _generate_ranger_credentials(conn: sqlite3.Connection) -> tuple[str, str, str]:
    """Generate unique ranger code, username, and strong readable password."""
    row = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM user_accounts").fetchone()
    seq = int(row["next_id"]) if row else 1
    while True:
        ranger_code = f"KL-{seq:04d}"
        ranger_username = f"kl{seq:04d}@kiemlam.tete.vn"
        exists = conn.execute(
            "SELECT 1 FROM user_accounts WHERE ranger_code = ? OR ranger_username = ?",
            (ranger_code, ranger_username),
        ).fetchone()
        if not exists:
            break
        seq += 1

    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789"
    raw_password = "KL@" + "".join(secrets.choice(alphabet) for _ in range(8))
    return ranger_code, ranger_username, raw_password


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _validate_upload_filename(
    filename: Optional[str],
    allowed_exts: set,
    *,
    allow_empty_ext: bool = False,
) -> str:
    """Validate upload filename against path traversal and extension whitelist; returns normalized extension."""
    raw = (filename or "").strip()
    if not raw:
        raise ValueError("Thiếu tên tệp tải lên.")
    if ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw:
        raise ValueError("Tên tệp không hợp lệ.")
    _, ext = os.path.splitext(raw)
    ext = ext.lower()
    if not ext:
        if allow_empty_ext:
            return ""
        raise ValueError("Tệp tải lên phải có phần mở rộng hợp lệ.")
    if ext not in allowed_exts:
        raise ValueError(f"Định dạng tệp '{ext}' không được phép tải lên.")
    return ext


def _save_safe_file(
    file_storage,
    folder: str,
    allowed_exts: set,
    ext_fallback: Optional[str] = None,
) -> Optional[Path]:
    """Save uploaded FileStorage under folder with UUID filename, extension whitelist, and boundary check."""
    if not file_storage or not (file_storage.filename or "").strip():
        return None

    ext = _validate_upload_filename(
        file_storage.filename,
        allowed_exts,
        allow_empty_ext=bool(ext_fallback),
    )
    final_ext = ext or ext_fallback or ""
    if final_ext not in allowed_exts:
        raise ValueError(f"Định dạng tệp '{final_ext}' không được phép tải lên.")

    base = Path(folder).resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = (base / f"{uuid.uuid4().hex}{final_ext}").resolve()
    target.relative_to(base)
    file_storage.save(str(target))
    return target


def _save_upload(file_storage, folder, ext_fallback, allowed_exts=None):
    exts = allowed_exts if allowed_exts is not None else (ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS)
    saved = _save_safe_file(file_storage, folder, exts, ext_fallback=ext_fallback)
    if not saved:
        return None
    rel = os.path.relpath(str(saved), os.path.join(app.root_path, "static"))
    return rel.replace("\\", "/")


def _safe_unlink_under(base_dir: str, rel_path: Optional[str]) -> bool:
    if not rel_path:
        return False

    base = Path(base_dir).resolve()
    target = (Path(app.root_path) / "static" / rel_path).resolve()

    try:
        target.relative_to(base)
    except ValueError:
        return False

    try:
        target.unlink(missing_ok=True)
        return True
    except OSError:
        return False


_init_db()

PAGE_NAME_MAP = {
    "/": "Trang chủ",
    "/about": "Giới thiệu",
    "/species": "Sổ tay Tê Tê",
    "/notes": "Sổ tay Tê Tê",
    "/tete-notes": "Sổ tay Tê Tê",
    "/scan": "Import Card ID",
    "/cctv": "Camera AI",
    "/hunter_spot": "Hunter Spot",
    "/map": "Bản đồ sinh thái",
    "/game": "Mini Game Tê Tê",
    "/login": "Đăng nhập",
    "/register": "Đăng ký",
    "/visitors": "Thống kê truy cập",
    "/traffic": "Thống kê truy cập",
    "/evaluate": "Đánh giá AI",
}


def _get_page_name(path: str) -> str:
    return PAGE_NAME_MAP.get(path, path)


def _get_client_ip():
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "127.0.0.1"


def _parse_ua(ua_str: str):
    ua_lower = (ua_str or "").lower()

    if "mobile" in ua_lower or "android" in ua_lower or "iphone" in ua_lower:
        device = "Điện thoại"
    elif "tablet" in ua_lower or "ipad" in ua_lower:
        device = "Máy tính bảng"
    else:
        device = "Máy tính"

    if "windows" in ua_lower:
        os_name = "Windows"
    elif "android" in ua_lower:
        os_name = "Android"
    elif "iphone" in ua_lower or "ipad" in ua_lower or "ipod" in ua_lower:
        os_name = "iOS"
    elif "macintosh" in ua_lower or "mac os" in ua_lower:
        os_name = "macOS"
    elif "linux" in ua_lower:
        os_name = "Linux"
    else:
        os_name = "Khác"

    if "edg/" in ua_lower:
        browser = "Edge"
    elif "opr/" in ua_lower or "opera" in ua_lower:
        browser = "Opera"
    elif "chrome/" in ua_lower and "chromium" not in ua_lower:
        browser = "Chrome"
    elif "safari/" in ua_lower and "chrome/" not in ua_lower:
        browser = "Safari"
    elif "firefox/" in ua_lower:
        browser = "Firefox"
    else:
        browser = "Khác"

    return browser, os_name, device


@app.before_request
def _track_visitor():
    if request.method != "GET":
        return
    path = request.path
    if (
        path.startswith("/static")
        or path.startswith("/api")
        or path.startswith("/html5game")
        or path.startswith("/TeTe_game")
        or path == "/favicon.ico"
        or any(
            path.endswith(ext)
            for ext in [
                ".css",
                ".js",
                ".png",
                ".jpg",
                ".jpeg",
                ".svg",
                ".ico",
                ".woff",
                ".woff2",
                ".ttf",
                ".map",
                ".mp4",
                ".pt",
            ]
        )
    ):
        return

    try:
        ip = _get_client_ip()
        ua_str = request.headers.get("User-Agent", "")
        browser, os_name, device = _parse_ua(ua_str)
        page_name = _get_page_name(path)
        referrer = request.referrer or ""
        created_at = _utc_now_iso()

        with _db() as conn:
            conn.execute(
                """
                INSERT INTO visits (ip_address, user_agent, browser, os_name, device_type, page_path, page_name, referrer, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ip, ua_str[:250], browser, os_name, device, path, page_name, referrer[:250], created_at),
            )
    except Exception as e:
        print(f"Error logging visit: {e}")

# ===== AI GIẢ LẬP =====
def analyze_audio(file_path):
    # Sau này thay bằng model TensorFlow/PyTorch
    return random.choice(["normal", "danger"])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/login")
def login():
    return render_template("login.html")

@app.route("/cctv")
def cctv():
    mode = request.args.get("mode", "animal")
    return render_template("camera.html", mode=mode)

@app.route("/map")
def map_view():
    # Default camera location (edit these values to match your real CCTV position)
    camera = {
        "id": "cctv-1",
        "name": "CCTV / AI CAM",
        "lat": 10.8231,   # Ho Chi Minh City (example)
        "lng": 106.6297,  # Ho Chi Minh City (example)
        "url": "/cctv",
        # Same stream used in templates/camera.html
        "stream_url": "http://192.168.1.3:8080/video",
    }
    return render_template("map.html", camera=camera)

@app.route("/register")
def goRegister():
    return render_template("register.html")

@app.route("/game")
def game():
    return render_template("TeTe_game/index.html")


@app.route("/scan")
@admin_page_required("Quét Thẻ Nhớ AI")
def scan():
    return render_template("scan.html")

@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/species")
@app.route("/notes")
@app.route("/tete-notes")
def species():
    return render_template("species_guide.html")


@app.route("/api/feedback", methods=["GET"])
def get_feedback():
    try:
        with _db() as conn:
            rows = conn.execute(
                """
                SELECT id, name, email, role, message, created_at
                FROM feedbacks
                ORDER BY id DESC
                LIMIT 30
                """
            ).fetchall()
        feedbacks = [
            {
                "id": r["id"],
                "name": r["name"],
                "email": r["email"],
                "role": r["role"] or "Cộng tác viên yêu thiên nhiên",
                "message": r["message"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return jsonify({"feedbacks": feedbacks})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback", methods=["POST"])
def post_feedback():
    data = request.get_json(silent=True) or request.form
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip()
    role = (data.get("role") or "").strip()
    message = (data.get("message") or "").strip()

    if not name or not message:
        return jsonify({"error": "Vui lòng nhập tên và lời nhắn của bạn."}), 400

    created_at = _utc_now_iso()
    try:
        with _db() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedbacks (name, email, role, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, email or None, role or "Khách truy cập", message, created_at),
            )
            feedback_id = cur.lastrowid
        return jsonify({
            "success": True,
            "message": "Cảm ơn bạn! Bình luận và lời nhắn của bạn đã được gửi thành công đến đội ngũ phát triển.",
            "feedback": {
                "id": feedback_id,
                "name": name,
                "email": email,
                "role": role or "Khách truy cập",
                "message": message,
                "created_at": created_at,
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/visits/stats", methods=["GET"])
def get_visit_stats():
    try:
        today_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today_prefix = f"{today_date}%"

        with _db() as conn:
            total_visits = conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
            unique_visitors = conn.execute("SELECT COUNT(DISTINCT ip_address) FROM visits").fetchone()[0]
            today_visits = conn.execute(
                "SELECT COUNT(*) FROM visits WHERE created_at LIKE ?", (today_prefix,)
            ).fetchone()[0]
            today_unique = conn.execute(
                "SELECT COUNT(DISTINCT ip_address) FROM visits WHERE created_at LIKE ?", (today_prefix,)
            ).fetchone()[0]

            last_row = conn.execute(
                "SELECT created_at, browser, os_name, device_type, page_name FROM visits ORDER BY id DESC LIMIT 1"
            ).fetchone()

            last_visit = None
            if last_row:
                last_visit = {
                    "created_at": last_row["created_at"],
                    "browser": last_row["browser"],
                    "os_name": last_row["os_name"],
                    "device_type": last_row["device_type"],
                    "page_name": last_row["page_name"],
                }

            rows = conn.execute(
                """
                SELECT id, browser, os_name, device_type, page_path, page_name, created_at
                FROM visits
                ORDER BY id DESC
                LIMIT 50
                """
            ).fetchall()

            recent_visits = [
                {
                    "id": r["id"],
                    "browser": r["browser"],
                    "os_name": r["os_name"],
                    "device_type": r["device_type"],
                    "page_path": r["page_path"],
                    "page_name": r["page_name"] or r["page_path"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

        return jsonify({
            "total_visits": total_visits,
            "unique_visitors": unique_visitors,
            "today_visits": today_visits,
            "today_unique": today_unique,
            "last_visit": last_visit,
            "recent_visits": recent_visits,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/visits/clear", methods=["POST"])
@admin_required
def clear_visits():
    try:
        with _db() as conn:
            conn.execute("DELETE FROM visits")
        return jsonify({"ok": True, "message": "Đã xóa toàn bộ lịch sử truy cập."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/visitors")
@app.route("/traffic")
def visitors_page():
    return render_template("visitors.html")


@app.route("/hunter_spot")
def hunter_spot():
    return render_template("camera.html", mode="hunter")

@app.route("/html5game/<path:filename>")
def gamemaker_html5game(filename):
    return send_from_directory(os.path.join(GAMEMAKER_DIR, "html5game"), filename)


@app.route("/TeTe_game/<path:filename>")
def gamemaker_root_files(filename):
    return send_from_directory(GAMEMAKER_DIR, filename)


@app.route("/api/events", methods=["GET"])
def list_events():
    try:
        limit = int(request.args.get("limit", "50"))
    except ValueError:
        limit = 50
    limit = max(1, min(limit, 200))

    with _db() as conn:
        rows = conn.execute(
            """
            SELECT id, event_type, probability, source, created_at, image_path, video_path
            FROM events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    events = []
    for r in rows:
        events.append(
            {
                "id": r["id"],
                "event_type": r["event_type"],
                "probability": r["probability"],
                "source": r["source"],
                "created_at": r["created_at"],
                "image_url": f"/static/{r['image_path']}" if r["image_path"] else None,
                "video_url": f"/static/{r['video_path']}" if r["video_path"] else None,
            }
        )

    return jsonify({"events": events})


@app.route("/api/events", methods=["POST"])
def create_event():
    event_type = (request.form.get("event_type") or "").strip()
    source = (request.form.get("source") or "").strip() or None

    prob_raw = request.form.get("probability")
    probability = None
    if prob_raw is not None and prob_raw != "":
        try:
            probability = float(prob_raw)
        except ValueError:
            probability = None

    if event_type not in {"TeTe", "CayVoiMoc", "Nguy hiem"}:
        return jsonify({"error": "event_type must be TeTe, CayVoiMoc, or Nguy hiem"}), 400

    snapshot = request.files.get("snapshot")
    video = request.files.get("video")

    try:
        image_path = _save_upload(snapshot, DETECTIONS_IMG_DIR, ".jpg", allowed_exts=ALLOWED_IMAGE_EXTS)
        video_path = _save_upload(video, DETECTIONS_VIDEO_DIR, ".webm", allowed_exts=ALLOWED_VIDEO_EXTS)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    created_at = _utc_now_iso()

    with _db() as conn:
        cur = conn.execute(
            """
            INSERT INTO events (event_type, probability, source, created_at, image_path, video_path)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (event_type, probability, source, created_at, image_path, video_path),
        )
        event_id = cur.lastrowid

    return jsonify(
        {
            "id": event_id,
            "event_type": event_type,
            "probability": probability,
            "source": source,
            "created_at": created_at,
            "image_url": f"/static/{image_path}" if image_path else None,
            "video_url": f"/static/{video_path}" if video_path else None,
        }
    )


@app.route("/api/events/clear", methods=["POST"])
@admin_required
def clear_events():
    with _db() as conn:
        rows = conn.execute("SELECT image_path, video_path FROM events").fetchall()
        conn.execute("DELETE FROM events")

    deleted_files = 0
    for r in rows:
        if _safe_unlink_under(DETECTIONS_DIR, r["image_path"]):
            deleted_files += 1
        if _safe_unlink_under(DETECTIONS_DIR, r["video_path"]):
            deleted_files += 1

    return jsonify({"ok": True, "deleted_files": deleted_files})

@app.route("/analyze", methods=["POST"])
@admin_required
def analyze():
    if "audio" not in request.files:
        return jsonify({"error": "Thiếu tệp âm thanh."}), 400
    audio = request.files["audio"]
    latitude = request.form.get("latitude")
    longitude = request.form.get("longitude")

    try:
        saved_path = _save_safe_file(audio, app.config["UPLOAD_FOLDER"], ALLOWED_AUDIO_EXTS)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    if not saved_path:
        return jsonify({"error": "Tệp âm thanh không hợp lệ."}), 400

    result = analyze_audio(str(saved_path))

    return jsonify({
        "status": result,
        "latitude": latitude,
        "longitude": longitude,
    })


def _read_uploaded_image_bgr():
    if "image" not in request.files and "file" not in request.files:
        return None, (jsonify({"error": "No image file provided"}), 400)

    file = request.files.get("image") or request.files.get("file")
    if (file.filename or "").strip():
        try:
            _validate_upload_filename(file.filename, ALLOWED_IMAGE_EXTS, allow_empty_ext=True)
        except ValueError as e:
            return None, (jsonify({"error": str(e)}), 400)

    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None, (jsonify({"error": "Invalid image format"}), 400)
    return img, None


@app.route("/api/predict", methods=["POST"])
def predict_api():
    """High-accuracy endpoint used by live CCTV monitoring (Ensemble by default)."""
    img, err = _read_uploaded_image_bgr()
    if err is not None:
        return err

    mode = (request.args.get("mode") or "ensemble").strip()
    try:
        conf_thresh = float(request.args.get("conf", 0.25))
    except ValueError:
        conf_thresh = 0.25

    res = ai_engine.predict(img, mode=mode, conf_thresh=conf_thresh)
    return jsonify({
        "detections": res["detections"],
        "clip_info": res.get("clip_info"),
        "image_size": res["image_size"],
        "latency_ms": res["latency_ms"],
        "model": res["model"],
    })


@app.route("/api/auth/sync", methods=["POST"])
def auth_sync():
    """Verify Firebase Auth token claims and sync role into server session."""
    data = request.get_json(silent=True) or {}
    id_token = (data.get("id_token") or "").strip()

    if not id_token:
        # Preserve explicit server-side session unless caller explicitly clears via /api/auth/logout
        if session.get("login_type") in ("ranger_local", "local_user") and session.get("user_email") and not data.get("force_clear"):
            is_admin = bool(session.get("is_admin"))
            return jsonify({
                "authenticated": True,
                "is_admin": is_admin,
                "role": session.get("user_role") or ("ranger" if is_admin else "guest"),
                "has_registered_role": True,
                "needs_role_selection": False,
                "email": session.get("user_email", ""),
                "ranger_code": session.get("ranger_code", ""),
                "ranger_username": session.get("ranger_username", ""),
                "login_type": session.get("login_type", ""),
            })
        session.clear()
        return jsonify({
            "authenticated": False,
            "is_admin": False,
            "role": "guest",
            "has_registered_role": False,
            "needs_role_selection": False,
            "email": "",
        })

    claims = _verify_firebase_id_token(id_token)
    if not claims:
        session.clear()
        return jsonify({
            "authenticated": False,
            "is_admin": False,
            "role": "guest",
            "has_registered_role": False,
            "needs_role_selection": False,
            "email": "",
            "error": "Chữ ký Firebase ID Token không hợp lệ hoặc đã hết hạn.",
        }), 401

    email = (claims.get("email") or "").strip().lower()
    display_name = (claims.get("name") or email.split("@")[0]).strip()

    with _db() as conn:
        acct = conn.execute(
            "SELECT * FROM user_accounts WHERE google_email = ?",
            (email,),
        ).fetchone()

    if acct:
        role = acct["role"]
        is_admin = role == "ranger"
        session["user_email"] = email
        session["display_name"] = acct["display_name"] or display_name
        session["user_role"] = role
        session["is_admin"] = is_admin
        session["ranger_code"] = acct["ranger_code"] or ""
        session["ranger_username"] = acct["ranger_username"] or ""
        session["login_type"] = "firebase"
        return jsonify({
            "authenticated": True,
            "is_admin": is_admin,
            "role": role,
            "has_registered_role": True,
            "needs_role_selection": False,
            "email": email,
            "display_name": session["display_name"],
            "ranger_code": session["ranger_code"],
            "ranger_username": session["ranger_username"],
            "login_type": "firebase",
        })

    # Google account chưa chọn Khách hoặc Kiểm lâm
    legacy_admin = _is_admin_email(email)
    session["user_email"] = email
    session["display_name"] = display_name
    session["user_role"] = "admin" if legacy_admin else "pending"
    session["is_admin"] = legacy_admin
    session["ranger_code"] = ""
    session["ranger_username"] = ""
    session["login_type"] = "firebase"
    return jsonify({
        "authenticated": True,
        "is_admin": legacy_admin,
        "role": "admin" if legacy_admin else "pending",
        "has_registered_role": False,
        "needs_role_selection": True,
        "email": email,
        "display_name": display_name,
        "ranger_code": "",
        "ranger_username": "",
        "login_type": "firebase",
    })


@app.route("/api/auth/select-role", methods=["POST"])
def auth_select_role():
    """Choose Guest ('guest') or Ranger ('ranger') after Google registration/login; issues Ranger credentials if Ranger."""
    data = request.get_json(silent=True) or {}
    id_token = (data.get("id_token") or "").strip()
    role = (data.get("role") or "").strip().lower()

    if role not in ("guest", "ranger"):
        return jsonify({"error": "Vai trò không hợp lệ. Vui lòng chọn Khách hoặc Kiểm lâm."}), 400

    claims = _verify_firebase_id_token(id_token)
    if not claims:
        return jsonify({"error": "Chữ ký phiên Google/Firebase không hợp lệ hoặc đã hết hạn. Vui lòng đăng nhập lại."}), 401

    email = (claims.get("email") or "").strip().lower()
    if not email:
        return jsonify({"error": "Không tìm thấy địa chỉ email từ tài khoản Google."}), 400
    display_name = (claims.get("name") or email.split("@")[0]).strip()
    now = _utc_now_iso()

    issued_password = None
    already_issued = False

    with _db() as conn:
        existing = conn.execute(
            "SELECT * FROM user_accounts WHERE google_email = ?",
            (email,),
        ).fetchone()

        if role == "guest":
            if existing and existing["role"] == "ranger" and existing["ranger_code"]:
                # Giữ lại mã Kiểm lâm cũ hay chuyển sang guest nếu người dùng chủ động chọn Khách
                conn.execute(
                    "UPDATE user_accounts SET role = 'guest', display_name = ?, updated_at = ? WHERE id = ?",
                    (display_name, now, existing["id"]),
                )
            elif existing:
                conn.execute(
                    "UPDATE user_accounts SET role = 'guest', display_name = ?, updated_at = ? WHERE id = ?",
                    (display_name, now, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO user_accounts
                    (google_email, display_name, role, ranger_code, ranger_username, ranger_password_hash, created_at, updated_at)
                    VALUES (?, ?, 'guest', NULL, NULL, NULL, ?, ?)
                    """,
                    (email, display_name, now, now),
                )
            conn.commit()

            session["user_email"] = email
            session["display_name"] = display_name
            session["user_role"] = "guest"
            session["is_admin"] = False
            session["ranger_code"] = ""
            session["ranger_username"] = ""
            session["login_type"] = "firebase"
            return jsonify({
                "ok": True,
                "role": "guest",
                "is_admin": False,
                "email": email,
                "display_name": display_name,
            })

        # role == "ranger" -> Máy cấp tài khoản Kiểm lâm cho họ
        if existing and existing["ranger_code"] and existing["ranger_password_hash"]:
            ranger_code = existing["ranger_code"]
            ranger_username = existing["ranger_username"]
            already_issued = True
            conn.execute(
                "UPDATE user_accounts SET role = 'ranger', display_name = ?, updated_at = ? WHERE id = ?",
                (display_name, now, existing["id"]),
            )
        else:
            ranger_code, ranger_username, issued_password = _generate_ranger_credentials(conn)
            pw_hash = _hash_password(issued_password)
            if existing:
                conn.execute(
                    """
                    UPDATE user_accounts
                    SET role = 'ranger', display_name = ?, ranger_code = ?, ranger_username = ?,
                        ranger_password_hash = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (display_name, ranger_code, ranger_username, pw_hash, now, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO user_accounts
                    (google_email, display_name, role, ranger_code, ranger_username, ranger_password_hash, created_at, updated_at)
                    VALUES (?, ?, 'ranger', ?, ?, ?, ?, ?)
                    """,
                    (email, display_name, ranger_code, ranger_username, pw_hash, now, now),
                )
        conn.commit()

    session["user_email"] = email
    session["display_name"] = display_name
    session["user_role"] = "ranger"
    session["is_admin"] = True
    session["ranger_code"] = ranger_code
    session["ranger_username"] = ranger_username
    session["login_type"] = "firebase"

    return jsonify({
        "ok": True,
        "role": "ranger",
        "is_admin": True,
        "email": email,
        "display_name": display_name,
        "already_issued": already_issued,
        "issued_account": {
            "ranger_code": ranger_code,
            "username": ranger_username,
            "password": issued_password,
            "google_email": email,
            "role_label": "Kiểm lâm (Quản trị viên)",
        },
    })


@app.route("/api/auth/local-register", methods=["POST"])
def auth_local_register():
    """Register a standard user account with username, email, and password."""
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not username or len(username) < 3 or " " in username:
        return jsonify({"error": "Tên đăng nhập phải có ít nhất 3 ký tự và không chứa khoảng trắng."}), 400
    if not email or "@" not in email or "." not in email.split("@")[-1]:
        return jsonify({"error": "Địa chỉ email không hợp lệ."}), 400
    if len(password) < 6:
        return jsonify({"error": "Mật khẩu phải có ít nhất 6 ký tự."}), 400

    now = _utc_now_iso()
    pw_hash = _hash_password(password)

    with _db() as conn:
        dup_user = conn.execute(
            "SELECT id FROM user_accounts WHERE LOWER(local_username) = ?",
            (username.lower(),),
        ).fetchone()
        if dup_user:
            return jsonify({"error": "Tên đăng nhập này đã tồn tại."}), 409

        existing_email = conn.execute(
            "SELECT * FROM user_accounts WHERE google_email = ?",
            (email,),
        ).fetchone()
        if existing_email:
            if existing_email["local_password_hash"]:
                return jsonify({"error": "Email này đã được đăng ký."}), 409
            conn.execute(
                """
                UPDATE user_accounts
                SET display_name = ?, local_username = ?, local_password_hash = ?, updated_at = ?
                WHERE id = ?
                """,
                (username, username, pw_hash, now, existing_email["id"]),
            )
        else:
            conn.execute(
                """
                INSERT INTO user_accounts
                (google_email, display_name, role, ranger_code, ranger_username, ranger_password_hash,
                 local_username, local_password_hash, created_at, updated_at)
                VALUES (?, ?, 'guest', NULL, NULL, NULL, ?, ?, ?, ?)
                """,
                (email, username, username, pw_hash, now, now),
            )
        conn.commit()

    return jsonify({
        "ok": True,
        "email": email,
        "username": username,
        "role": "guest",
    })


@app.route("/api/auth/local-login", methods=["POST"])
@app.route("/api/auth/ranger-login", methods=["POST"])
def auth_ranger_login():
    """Authenticate using Ranger credentials (KL-XXXX / klXXXX@kiemlam.tete.vn) or locally registered username/email."""
    data = request.get_json(silent=True) or {}
    identifier = (data.get("identifier") or data.get("email") or "").strip()
    password = (data.get("password") or "").strip()

    if not identifier or not password:
        return jsonify({"error": "Vui lòng nhập đầy đủ tài khoản và mật khẩu."}), 400

    ident_lower = identifier.lower()
    ident_upper = identifier.upper()

    with _db() as conn:
        acct = conn.execute(
            """
            SELECT * FROM user_accounts
            WHERE LOWER(ranger_username) = ?
               OR UPPER(ranger_code) = ?
               OR LOWER(google_email) = ?
               OR LOWER(local_username) = ?
            """,
            (ident_lower, ident_upper, ident_lower, ident_lower),
        ).fetchone()

    if not acct:
        return jsonify({"not_ranger_account": True, "not_local_account": True, "error": "Không tìm thấy tài khoản."}), 404

    is_ranger_ident = (
        (acct["ranger_code"] and acct["ranger_code"].upper() == ident_upper)
        or (acct["ranger_username"] and acct["ranger_username"].lower() == ident_lower)
    )

    if is_ranger_ident:
        if acct["role"] != "ranger" or not _verify_password(password, acct["ranger_password_hash"]):
            return jsonify({"error": "Mật khẩu tài khoản Kiểm lâm không chính xác!"}), 401
        login_type = "ranger_local"
        is_admin = True
        role = "ranger"
    elif acct["local_password_hash"]:
        if not _verify_password(password, acct["local_password_hash"]):
            return jsonify({"error": "Tài khoản hoặc mật khẩu không chính xác!"}), 401
        login_type = "local_user"
        role = acct["role"] or "guest"
        is_admin = role == "ranger"
    else:
        return jsonify({"not_ranger_account": True, "not_local_account": True, "error": "Dùng xác thực Google/Firebase."}), 404

    session["user_email"] = acct["google_email"]
    session["display_name"] = acct["display_name"] or acct["local_username"] or acct["ranger_code"] or acct["google_email"]
    session["user_role"] = role
    session["is_admin"] = is_admin
    session["ranger_code"] = acct["ranger_code"] or ""
    session["ranger_username"] = acct["ranger_username"] or ""
    session["login_type"] = login_type

    return jsonify({
        "ok": True,
        "role": role,
        "is_admin": is_admin,
        "email": acct["google_email"],
        "ranger_code": session["ranger_code"],
        "ranger_username": session["ranger_username"],
        "display_name": session["display_name"],
        "login_type": login_type,
    })


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"ok": True})


@app.route("/api/auth/status", methods=["GET"])
def auth_status():
    is_admin = bool(session.get("is_admin"))
    user_email = session.get("user_email", "")
    login_type = session.get("login_type", "")
    authenticated = bool(user_email or login_type == "ranger_local")
    return jsonify({
        "authenticated": authenticated,
        "is_admin": is_admin,
        "role": session.get("user_role") or ("admin" if is_admin else "guest"),
        "email": user_email,
        "ranger_code": session.get("ranger_code", ""),
        "ranger_username": session.get("ranger_username", ""),
        "display_name": session.get("display_name", ""),
        "login_type": login_type,
    })


@app.route("/api/predict_pt", methods=["POST"])
@admin_required
def predict_pt_api():
    """Suy luận độ chính xác cao (Ensemble YOLO26n + YOLOv8 + CLAHE + CLIP) hoặc model đơn lẻ."""
    img, err = _read_uploaded_image_bgr()
    if err is not None:
        return err

    mode = (request.args.get("mode") or "ensemble").strip()
    try:
        conf_thresh = float(request.args.get("conf", 0.25))
    except ValueError:
        conf_thresh = 0.25

    try:
        res = ai_engine.predict(img, mode=mode, conf_thresh=conf_thresh)
        res["model"] = (
            "Ensemble (YOLO26n + YOLOv8 + CLIP ViT-B-32)"
            if mode == "ensemble"
            else res["model"]
        )
        return jsonify(res)
    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/evaluate")
@admin_page_required("Đánh giá mô hình AI")
def evaluate_page():
    return render_template("evaluate.html")


@app.route("/api/evaluate/models", methods=["GET"])
@admin_required
def evaluate_models_list():
    return jsonify({"models": ai_engine.available_models()})


@app.route("/api/evaluate/local_samples", methods=["GET"])
@admin_required
def evaluate_local_samples():
    """Return existing camera-trap / event snapshots in static/detections/images for honest audit."""
    if not os.path.isdir(DETECTIONS_IMG_DIR):
        return jsonify({"samples": []})

    # Load verified labels from static/detections/gt_labels.json if present
    gt_file = os.path.join(DETECTIONS_DIR, "gt_labels.json")
    gt_map = {}
    if os.path.isfile(gt_file):
        try:
            with open(gt_file, "r", encoding="utf-8") as f:
                gt_map = json.load(f)
        except Exception:
            gt_map = {}

    samples = []
    for fname in sorted(os.listdir(DETECTIONS_IMG_DIR)):
        if os.path.splitext(fname)[1].lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        entry = gt_map.get(fname, {})
        samples.append({
            "filename": fname,
            "url": f"/static/detections/images/{fname}",
            "gt_label": entry.get("label", ""),
            "note": entry.get("note", ""),
        })
    return jsonify({"samples": samples})


@app.route("/api/evaluate/run", methods=["POST"])
@admin_required
def evaluate_run_api():
    """
    Run genuine ground-truth evaluation on either:
      - Uploaded images + manifest JSON (and optional YOLO .txt annotation files)
      - Local audit snapshots with explicit user-confirmed GT labels from manifest
    """
    try:
        conf_thresh = float(request.form.get("conf", 0.25))
    except ValueError:
        conf_thresh = 0.25

    models_raw = request.form.get("models") or '["ensemble"]'
    try:
        model_list = json.loads(models_raw)
        if not isinstance(model_list, list) or not model_list:
            model_list = ["ensemble"]
    except Exception:
        model_list = [models_raw]

    manifest_raw = request.form.get("manifest") or "[]"
    try:
        manifest = json.loads(manifest_raw)
    except Exception:
        manifest = []

    use_local = request.form.get("use_local", "0") == "1"
    samples = []

    if use_local:
        for item in manifest:
            if not isinstance(item, dict):
                continue
            fname = os.path.basename(item.get("filename") or "")
            raw_gt = (item.get("gt_label") or "").strip()
            yolo_txt = (item.get("yolo_txt") or "").strip()
            if not fname or (not raw_gt and not yolo_txt):
                continue
            fpath = os.path.join(DETECTIONS_IMG_DIR, fname)
            if not os.path.isfile(fpath):
                continue
            img = cv2.imread(fpath)
            if img is None:
                continue
            h, w = img.shape[:2]
            gt_boxes = []
            if yolo_txt:
                parsed_lbl, gt_boxes = parse_yolo_txt_labels(yolo_txt, w, h)
                gt_label = normalize_gt_label(raw_gt) if raw_gt else parsed_lbl
            else:
                gt_label = normalize_gt_label(raw_gt)
            samples.append({
                "filename": fname,
                "image_bgr": img,
                "gt_label": gt_label,
                "gt_boxes": gt_boxes,
            })
    else:
        uploaded_files = request.files.getlist("files")
        manifest_by_name = {
            (m.get("filename") or ""): m for m in manifest if isinstance(m, dict)
        }
        # Also map YOLO .txt files by stem
        txt_by_stem = {}
        img_files = []
        for f in uploaded_files:
            fn = f.filename or ""
            if ".." in fn or "\x00" in fn:
                return jsonify({"error": "Tên tệp không hợp lệ."}), 400
            ext = os.path.splitext(fn)[1].lower()
            if ext == ".txt":
                stem = os.path.splitext(os.path.basename(fn))[0]
                txt_by_stem[stem] = f.read().decode("utf-8", errors="ignore")
            elif ext in ALLOWED_IMAGE_EXTS:
                img_files.append(f)

        for f in img_files:
            fn = f.filename or ""
            raw = f.read()
            nparr = np.frombuffer(raw, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            meta = manifest_by_name.get(fn) or manifest_by_name.get(os.path.basename(fn)) or {}
            gt_raw = (meta.get("gt_label") or "").strip()
            stem = os.path.splitext(os.path.basename(fn))[0]
            yolo_txt = meta.get("yolo_txt") or txt_by_stem.get(stem, "")

            gt_boxes = []
            if yolo_txt:
                parsed_lbl, gt_boxes = parse_yolo_txt_labels(yolo_txt, w, h)
                gt_label = normalize_gt_label(gt_raw) if gt_raw else parsed_lbl
            elif gt_raw:
                gt_label = normalize_gt_label(gt_raw)
            else:
                # Try inferring from folder name if path contains pangolin/civet/negative
                gt_label = normalize_gt_label(os.path.dirname(fn))

            samples.append({
                "filename": fn,
                "image_bgr": img,
                "gt_label": gt_label,
                "gt_boxes": gt_boxes,
            })

    if not samples:
        return jsonify({"error": "Không có ảnh hợp lệ có nhãn Ground Truth để đánh giá."}), 400

    reports = []
    for m in model_list:
        rep = evaluate_dataset(ai_engine, samples, mode=m, conf_thresh=conf_thresh)
        reports.append(rep)

    return jsonify({
        "ok": True,
        "sample_count": len(samples),
        "reports": reports,
    })


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(host=host, port=port, debug=debug_mode)

