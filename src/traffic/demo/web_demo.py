"""Serve the local GTSRB classroom demo with ONNX Runtime on CPU.

traffic web
"""

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from traffic import ROOT
from traffic.gtsrb import CLASSES
from traffic.inference.preprocess import crop_resize
from traffic.inference.runtime import make_onnx_runner, model_names, predict

WEB = Path(__file__).with_name("web")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/demo.css": ("demo.css", "text/css; charset=utf-8"),
    **{
        f"/{name}.js": (f"{name}.js", "text/javascript; charset=utf-8")
        for name in ("demo", "site", "report", "charts")
    },
    **{
        f"/{page}": ("report.html", "text/html; charset=utf-8")
        for page in ("dataset", "experiments", "training", "comparison")
    },
    "/report.json": ("report.json", "application/json"),
    **{
        f"/images/{image.name}": (image.relative_to(WEB), "image/png")
        for image in (WEB / "images").glob("*.png")
    },
}
CLASS_CATALOG = [
    {"id": class_id, "zh": zh, "en": en, "image": f"/meta/{class_id}.png"}
    for class_id, (zh, en) in enumerate(CLASSES)
]
META_IMAGES = {item["image"]: WEB / "images" / f"{item['id']}.png" for item in CLASS_CATALOG}
# Names shown on the page. Models not listed here use their name from the delivered metadata.
DISPLAY_NAMES = {"simplecnn": "SimpleCNN", "resnet18": "ResNet18", "vgg11bn": "VGG11-BN"}
OPTIMIZER_NAMES = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


class DemoHandler(BaseHTTPRequestHandler):
    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, status, data):
        self.respond(status, "application/json", json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/api/models":
            self.respond_json(HTTPStatus.OK, self.models)
        elif self.path == "/api/classes":
            self.respond_json(HTTPStatus.OK, CLASS_CATALOG)
        elif self.path in META_IMAGES:
            try:
                image = META_IMAGES[self.path].read_bytes()
            except FileNotFoundError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.respond(HTTPStatus.OK, "image/png", image)
        elif self.path in ASSETS:
            filename, content_type = ASSETS[self.path]
            self.respond(HTTPStatus.OK, content_type, (WEB / filename).read_bytes())
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": "请选择一张图片。"})
            return
        if size > MAX_UPLOAD_SIZE:
            self.respond_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "图片大小不能超过 10 MB。"})
            return

        payload = self.rfile.read(size)
        try:
            with Image.open(BytesIO(payload), formats=IMAGE_FORMATS) as image:
                pixels = crop_resize(ImageOps.exif_transpose(image))
        except (OSError, ValueError, Image.DecompressionBombError):
            self.respond_json(
                HTTPStatus.BAD_REQUEST, {"error": "无法读取这张图片。请上传有效的 JPG、PNG 或 WebP 文件。"}
            )
            return

        results = []
        for name, runner in self.runners.items():
            results.append(
                {
                    "name": DISPLAY_NAMES.get(name, runner[0].get("display_name", name)),
                    "predictions": [
                        {"classId": class_id, "zh": zh, "en": en, "score": score}
                        for class_id, zh, en, score in predict(runner, pixels, 3)
                    ],
                }
            )
        self.respond_json(HTTPStatus.OK, results)


def main():
    with ThreadingHTTPServer(("127.0.0.1", 8000), DemoHandler) as server:
        print("正在加载 ONNX 模型…", flush=True)
        DemoHandler.runners = {name: make_onnx_runner(name) for name in model_names()}
        DemoHandler.models = []
        for name, (meta, _) in DemoHandler.runners.items():
            experiment = meta["experiment_id"]
            record = ROOT / "experiments" / name / f"{experiment}.json"
            config = json.loads(record.read_text(encoding="utf-8"))["config"]
            optimizer = config["optimizer"]
            DemoHandler.models.append(
                {
                    "name": DISPLAY_NAMES.get(name, meta.get("display_name", name)),
                    "experiment": experiment,
                    "params": meta["params"],
                    "optimizer": OPTIMIZER_NAMES.get(optimizer, optimizer),
                    "learningRate": config["lr"],
                }
            )
        print("演示已就绪，打开 http://127.0.0.1:8000", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
