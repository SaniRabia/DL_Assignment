import torch
c = torch.load("models/model.pth", map_location="cpu")
print("arch:", c.get("arch"))
print("num_classes:", c.get("num_classes"))
print("img_size:", c.get("img_size"))

sd = c.get("model_state", {})
keys = list(sd.keys())
print("total state keys:", len(keys))
print("first 40 keys:")
for k in keys[:40]:
    print(" ", k)
