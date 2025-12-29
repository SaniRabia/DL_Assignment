import os, json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


# ---------- Your captions ----------
CAPTION_MAP = {
    "applauding": "The person is applauding (clapping hands).",
    "brushing_teeth": "The person is brushing their teeth.",
    "cleaning_the_floor": "The person is cleaning the floor.",
    "climbing": "The person is climbing.",
    "cooking": "The person is cooking.",
    "cutting_vegetables": "The person is cutting vegetables.",
    "drinking": "The person is drinking a beverage.",
    "jumping": "The person is jumping.",
    "phoning": "The person is using a phone (phoning).",
    "playing_guitar": "The person is playing a guitar."
}


class CNN_LSTM_Classifier(nn.Module):
    """
    EXACT working idea:
    ResNet18 feature map (512,7,7) -> treat 7x7 spatial grid as sequence of 49 steps -> LSTM -> FC
    """
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])  # (B,512,7,7)
        self.lstm = nn.LSTM(512, 256, batch_first=True)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        feat = self.cnn(x)  # (B,512,7,7)
        b, c, h, w = feat.shape
        seq = feat.permute(0, 2, 3, 1).contiguous().view(b, h*w, c)  # (B,49,512)
        _, (hn, _) = self.lstm(seq)
        return self.fc(hn[-1])


_CACHE = {"model": None, "tf": None, "idx_to_class": None, "device": None, "img_size": None}


def _find_model_file(model_dir: str):
    # support both names
    candidates = [
        os.path.join(model_dir, "actionsense_recognition.pth"),
        os.path.join(model_dir, "model.pth"),
        os.path.join(model_dir, "model.pth.tar"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Model file not found in {model_dir}. Expected actionsense_recognition.pth or model.pth")


def _load_idx_to_class(model_dir: str):
    idx2_path = os.path.join(model_dir, "idx_to_class.json")
    if not os.path.isfile(idx2_path):
        raise FileNotFoundError(f"Missing mapping: {idx2_path}")
    with open(idx2_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # ensure keys are strings for consistency
    return {str(k): v for k, v in data.items()}


def _build_tf(img_size: int):
    # EXACT old preprocessing (no ImageNet normalize)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])


def load_once(model_dir: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pth_path = _find_model_file(model_dir)
    idx_to_class = _load_idx_to_class(model_dir)

    ckpt = torch.load(pth_path, map_location=device)
    img_size = int(ckpt.get("img_size", 224))
    num_classes = int(ckpt.get("num_classes", len(idx_to_class)))

    model = CNN_LSTM_Classifier(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    tf = _build_tf(img_size)

    _CACHE.update({
        "model": model,
        "tf": tf,
        "idx_to_class": idx_to_class,
        "device": device,
        "img_size": img_size
    })


def predict_image(image_path: str, model_dir: str = "models"):
    if _CACHE["model"] is None:
        load_once(model_dir)

    model = _CACHE["model"]
    tf = _CACHE["tf"]
    idx_to_class = _CACHE["idx_to_class"]
    device = _CACHE["device"]

    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        idx = int(torch.argmax(logits, dim=-1).item())

    label = idx_to_class.get(str(idx), "unknown")
    action = label.replace("_", " ").title()

    # caption from map (best), otherwise generic
    caption = CAPTION_MAP.get(label, f"A person is {label.replace('_',' ')}.")
    return {"action": action, "caption": caption}
