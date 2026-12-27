import cv2, numpy as np, torch
from pathlib import Path
from src.unet_model import UNet
ROOT=Path(__file__).resolve().parent
device="cuda" if torch.cuda.is_available() else "cpu"
model=UNet().to(device); model.load_state_dict(torch.load(ROOT/"models/unet.pth",map_location=device)); model.eval()
ious=[]; dices=[]
for mp in (ROOT/"data/masks").rglob("*.png"):
    ip=ROOT/"data/frames"/mp.parent.name/mp.name
    if not ip.exists(): continue
    x=cv2.imread(str(ip),0); y=cv2.imread(str(mp),0)
    x=cv2.resize(x,(256,256)).astype("float32")/255
    y=cv2.resize(y,(256,256),interpolation=cv2.INTER_NEAREST)>127
    with torch.no_grad():
        pred=torch.sigmoid(model(torch.tensor(x[None,None],device=device)))[0,0].cpu().numpy()>0.5
    inter=np.logical_and(pred,y).sum(); union=np.logical_or(pred,y).sum()
    ious.append(inter/union if union else 1.0)
    dices.append((2*inter)/(pred.sum()+y.sum()) if pred.sum()+y.sum() else 1.0)
if not ious: raise SystemExit("No matching annotated image/mask pairs found.")
print(f"Evaluated {len(ious)} masks | IoU={np.mean(ious):.4f} | Dice={np.mean(dices):.4f}")
print("For a defensible result, evaluate on held-out videos, not the same images used for training.")
