import os
import uuid
import importlib.util
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

APP_NAME = "ActionVista"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


DEPLOY_FILE = os.path.join(BASE_DIR, "deploy_infer_pytorch.py")
spec = importlib.util.spec_from_file_location("deploy_infer_pytorch", DEPLOY_FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
predict_image = mod.predict_image


@app.get("/")
def index():
    return render_template("index.html", title=APP_NAME)


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field found"}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"ok": False, "error": "No file selected"}), 400

    if not allowed_file(f.filename):
        return jsonify({"ok": False, "error": "Invalid file type. Upload png/jpg/jpeg/webp"}), 400

    safe_name = secure_filename(f.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    img_path = os.path.join(UPLOAD_DIR, unique_name)
    f.save(img_path)

    try:
        result = predict_image(img_path, model_dir=MODEL_DIR)
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    finally:
        try:
            os.remove(img_path)
        except Exception:
            pass


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
