from pathlib import Path
import cv2, json, math, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"; OUT=ROOT/"outputs"; MODELS=ROOT/"models"
for d in [OUT,MODELS,DATA/"frames",DATA/"processed",DATA/"masks"]: d.mkdir(parents=True,exist_ok=True)

def videos():
    return sorted((DATA/"videos").glob("*.mp4"))

def run_metadata():
    rows=[]
    for f in videos():
        cap=cv2.VideoCapture(str(f))
        fps=cap.get(cv2.CAP_PROP_FPS); n=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w=cap.get(cv2.CAP_PROP_FRAME_WIDTH); h=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        rows.append({"video_filename":f.name,"width":int(w),"height":int(h),
                     "reported_fps":fps,"frame_count":int(n),
                     "duration_seconds_reported":n/fps if fps and fps>0 else np.nan,
                     "fps_warning":"VERIFY unusually high fps" if fps>100 else ""})
    df=pd.DataFrame(rows); df.to_csv(OUT/"video_metadata.csv",index=False)
    print(df.to_string(index=False)); return df

def extract_frames(sample_fps=1.0):
    if sample_fps<=0: raise ValueError("sample-fps must be positive")
    rows=[]
    for f in videos():
        cap=cv2.VideoCapture(str(f)); fps=cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps<=0: print("Skipping invalid FPS:",f.name); cap.release(); continue
        stride=max(1,int(round(fps/sample_fps)))
        outdir=DATA/"frames"/f.stem; outdir.mkdir(parents=True,exist_ok=True)
        i=0; saved=0
        while True:
            ok,frame=cap.read()
            if not ok: break
            if i%stride==0:
                t=i/fps; name=f"frame_{i:08d}_t{t:.4f}s.png"
                cv2.imwrite(str(outdir/name),frame)
                rows.append({"video_filename":f.name,"frame_filename":name,
                             "frame_index":i,"timestamp_seconds_reported":t})
                saved+=1
            i+=1
        cap.release(); print(f"{f.name}: saved {saved} frames")
    pd.DataFrame(rows).to_csv(OUT/"frame_index.csv",index=False)
    print("Saved frame index:",OUT/"frame_index.csv")

def preprocess(img):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) if img.ndim==3 else img.copy()
    den=cv2.GaussianBlur(gray,(5,5),0)
    den=cv2.medianBlur(den,3)
    enhanced=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(den)
    return gray,enhanced

def otsu_mask(gray):
    """Conservative bright-region Otsu baseline; rejects blank/near-blank frames."""
    if gray is None or gray.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    if float(np.std(gray)) < 3.0 or int(gray.max()) - int(gray.min()) < 8:
        return np.zeros_like(gray, dtype=np.uint8)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    _,mask=cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if n>1:
        k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        mask=np.where(lab==k,255,0).astype("uint8")
    fraction=float(np.count_nonzero(mask))/mask.size
    if fraction > 0.80 or fraction < 0.00005:
        mask=np.zeros_like(gray,dtype=np.uint8)
    return mask


def process_frames():
    frame_dirs=[p for p in (DATA/"frames").iterdir() if p.is_dir()]
    for folder in frame_dirs:
        outdir=DATA/"processed"/folder.name; outdir.mkdir(parents=True,exist_ok=True)
        for fp in sorted(folder.glob("*.png")):
            img=cv2.imread(str(fp),cv2.IMREAD_COLOR)
            if img is None: continue
            gray,enh=preprocess(img); mask=otsu_mask(enh)
            cv2.imwrite(str(outdir/fp.name.replace(".png","_gray.png")),gray)
            cv2.imwrite(str(outdir/fp.name.replace(".png","_enhanced.png")),enh)
            cv2.imwrite(str(outdir/fp.name.replace(".png","_otsu_mask.png")),mask)
            # Optional trained U-Net inference; Otsu baseline is always retained.
            model_path=MODELS/"unet.pth"
            if model_path.exists():
                try:
                    import torch
                    from .unet_model import UNet
                    device="cuda" if torch.cuda.is_available() else "cpu"
                    net=UNet().to(device); net.load_state_dict(torch.load(model_path,map_location=device)); net.eval()
                    x=cv2.resize(enh,(256,256)).astype("float32")/255.0
                    with torch.no_grad():
                        logits=net(torch.tensor(x[None,None],dtype=torch.float32,device=device))
                        pred=(torch.sigmoid(logits)[0,0].cpu().numpy()>0.5).astype("uint8")*255
                    pred=cv2.resize(pred,(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(str(outdir/fp.name.replace(".png","_unet_mask.png")),pred)
                except Exception as exc:
                    print("U-Net inference unavailable for",fp.name,":",exc)
    print("Preprocessed images and Otsu masks saved under data/processed/")

def shape_features(mask):
    cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return {k:np.nan for k in ["area_px","perimeter_px","length_px","width_px","aspect_ratio","circularity","solidity","centroid_x","centroid_y","eccentricity"]}
    c=max(cnts,key=cv2.contourArea); area=float(cv2.contourArea(c)); peri=float(cv2.arcLength(c,True))
    (cx,cy),(rw,rh),ang=cv2.minAreaRect(c); length=max(rw,rh); width=min(rw,rh)
    hull=cv2.convexHull(c); hull_area=cv2.contourArea(hull)
    circularity=(4*np.pi*area/(peri*peri)) if peri>0 else np.nan
    solidity=area/hull_area if hull_area>0 else np.nan
    ecc=np.nan
    if len(c)>=5:
        (_, _),(ma,mi),_=cv2.fitEllipse(c)
        major=max(ma,mi); minor=min(ma,mi)
        ecc=math.sqrt(max(0,1-(minor/major)**2)) if major>0 else np.nan
    return {"area_px":area,"perimeter_px":peri,"length_px":length,"width_px":width,
            "aspect_ratio":length/width if width>0 else np.nan,"circularity":circularity,
            "solidity":solidity,"centroid_x":cx,"centroid_y":cy,"eccentricity":ecc}

def optical_features(gray,mask):
    pix=gray[mask>0]
    if len(pix)==0: pix=gray.reshape(-1)
    hist=np.bincount(pix,minlength=256).astype(float); prob=hist[hist>0]/hist.sum()
    entropy=float(-(prob*np.log2(prob)).sum())
    return {"mean_intensity":float(pix.mean()),"max_intensity":int(pix.max()),
            "min_intensity":int(pix.min()),"intensity_std":float(pix.std()),
            "integrated_intensity":float(pix.sum()),"intensity_entropy":entropy}

def extract_features():
    rows=[]
    for f in videos():
        folder=DATA/"processed"/f.stem
        for mp in sorted(folder.glob("*_otsu_mask.png")):
            stem=mp.name.replace("_otsu_mask.png","")
            grayp=folder/(stem+"_gray.png")
            mask=cv2.imread(str(mp),0); gray=cv2.imread(str(grayp),0)
            if mask is None or gray is None: continue
            import re
            m=re.search(r"frame_(\d+)_t([0-9.]+)s",stem)
            idx=int(m.group(1)) if m else len(rows); ts=float(m.group(2)) if m else np.nan
            row={"video_filename":f.name,"frame_index":idx,"timestamp_seconds_reported":ts,
                 "mask_valid":bool(np.count_nonzero(mask)>0)}
            row.update(shape_features(mask)); row.update(optical_features(gray,mask)); rows.append(row)
    if not rows:
        raise RuntimeError("No processed frames found. Run --step extract and --step process first.")
    df=pd.DataFrame(rows).sort_values(["video_filename","frame_index"]).reset_index(drop=True)
    for col,outcol in [("area_px","area_change"),("mean_intensity","intensity_change"),("circularity","shape_change")]:
        df[outcol]=df.groupby("video_filename")[col].diff().abs()
        dt=df.groupby("video_filename")["timestamp_seconds_reported"].diff()
        df[outcol+"_rate"]=df[outcol]/dt.replace(0,np.nan)
    dx=df.groupby("video_filename")["centroid_x"].diff()
    dy=df.groupby("video_filename")["centroid_y"].diff()
    df["centroid_displacement"]=np.sqrt(dx**2+dy**2)
    cfg=json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
    sample_fps=float(cfg.get("sample_fps",10.0))
    weights=[.25]*4
    for win in [.1,.5,1.0]:
        window_n=max(2,int(round(win*sample_fps))+1)
        pieces=[]
        for vid,g in df.groupby("video_filename",sort=False):
            g=g.sort_values("timestamp_seconds_reported").copy()
            vals=[g["area_px"].rolling(window_n,min_periods=2).std(),
                  g["mean_intensity"].rolling(window_n,min_periods=2).std(),
                  g["circularity"].rolling(window_n,min_periods=2).std(),
                  g["centroid_displacement"].rolling(window_n,min_periods=2).mean()]
            def norm(x):
                arr=x.to_numpy(dtype=float)
                q=np.nanpercentile(arr,95) if np.isfinite(arr).any() else np.nan
                if not np.isfinite(q) or q<=0: return np.full(len(arr),np.nan)
                return np.clip(arr/q,0,1)
            A,I,S,C=map(norm,vals)
            valid=np.isfinite(A)&np.isfinite(I)&np.isfinite(S)&np.isfinite(C)
            J=np.full(len(g),np.nan)
            J[valid]=sum(w*x[valid] for w,x in zip(weights,[A,I,S,C]))
            g[f"AFI_{win}s"]=A; g[f"IFI_{win}s"]=I; g[f"SFI_{win}s"]=S; g[f"CMI_{win}s"]=C
            g[f"MSI_{win}s"]=np.exp(-J)
            pieces.append(g)
        df=pd.concat(pieces,ignore_index=True).sort_values(["video_filename","frame_index"])
    df.to_csv(OUT/"frame_features.csv",index=False)
    df.to_csv(OUT/"frame_features_with_msi.csv",index=False)
    print(f"Features calculated for {len(df)} sampled frames.")
    print("Initial rows remain blank until enough frames exist for each temporal window.")


def load_mapping():
    p=DATA/"metadata"/"video_experiment_mapping.csv"
    if not p.exists(): return None
    m=pd.read_csv(p)
    m=m[m["video_filename"].notna() & (m["video_filename"].astype(str).str.strip()!="")]
    return m

def correlation():
    f=OUT/"frame_features_with_msi.csv"
    if not f.exists(): raise FileNotFoundError("Run --step features first")
    df=pd.read_csv(f); mp=load_mapping()
    if mp is None or mp.empty:
        print("No video-to-experiment mapping yet. Correlation with Excel parameters is skipped.")
        return
    xls=pd.read_excel(DATA/"FLUENCE_WITH_VIDEO_PATH.xlsx")
    xls=xls.rename(columns={"EXP.":"experiment_id","Power (W)":"laser_power_W",
        "Speed (mm/s)":"scanning_speed_mm_s","Fluence":"fluence","Beat Height (mm)":"bead_height_mm","Remarks":"remarks"})
    joined=df.merge(mp[["experiment_id","video_filename"]],on="video_filename").merge(xls,on="experiment_id")
    joined.to_csv(OUT/"features_with_process_parameters.csv",index=False)
    cols=["laser_power_W","scanning_speed_mm_s","fluence","bead_height_mm","area_px","mean_intensity","aspect_ratio","MSI_0.5s"]
    cols=[c for c in cols if c in joined]
    corr=joined[cols].corr(numeric_only=True); corr.to_csv(OUT/"correlation_matrix.csv")
    plt.figure(figsize=(9,7)); plt.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm"); plt.colorbar(label="Correlation")
    plt.xticks(range(len(cols)),cols,rotation=60,ha="right"); plt.yticks(range(len(cols)),cols)
    plt.title("Correlation matrix — mapped experiments"); plt.tight_layout()
    plt.savefig(OUT/"correlation_heatmap.png",dpi=180); plt.close()
    print("Mapped correlation outputs saved. Rows:",len(joined))

def anomaly():
    f=OUT/"frame_features_with_msi.csv"
    if not f.exists(): raise FileNotFoundError("Run --step features first")
    df=pd.read_csv(f)
    cols=["area_px","aspect_ratio","circularity","mean_intensity","intensity_std","area_change","intensity_change","centroid_displacement","MSI_0.5s"]
    X=df[cols].replace([np.inf,-np.inf],np.nan)
    # Train per all data as unsupervised demonstration; video-level split is preferred for final scientific validation.
    prep=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    Z=prep.fit_transform(X)
    models={"IsolationForest":IsolationForest(contamination=0.05,random_state=42),
            "OneClassSVM":OneClassSVM(nu=0.05,kernel="rbf",gamma="scale")}
    for name,model in models.items():
        model.fit(Z); score=-model.decision_function(Z).ravel()
        df[name+"_anomaly_score"]=score
        df[name+"_is_anomaly"]=model.predict(Z)==-1
    # Classical dense autoencoder (PyTorch optional); if unavailable, record clear status.
    try:
        import torch
        from torch import nn
        torch.manual_seed(42)
        z=torch.tensor(Z,dtype=torch.float32)
        net=nn.Sequential(nn.Linear(Z.shape[1],16),nn.ReLU(),nn.Linear(16,4),nn.ReLU(),
                          nn.Linear(4,16),nn.ReLU(),nn.Linear(16,Z.shape[1]))
        opt=torch.optim.Adam(net.parameters(),lr=1e-3)
        for epoch in range(40):
            opt.zero_grad(); pred=net(z); loss=((pred-z)**2).mean(); loss.backward(); opt.step()
        with torch.no_grad(): err=((net(z)-z)**2).mean(dim=1).numpy()
        df["Autoencoder_anomaly_score"]=err
        threshold=np.quantile(err,.95); df["Autoencoder_is_anomaly"]=err>threshold
        torch.save(net.state_dict(),MODELS/"autoencoder.pth")
    except Exception as e:
        print("Autoencoder skipped (install requirements-unet.txt / PyTorch):",e)
    df.to_csv(OUT/"anomaly_results.csv",index=False)
    import joblib
    joblib.dump({"preprocessor":prep,"models":models,"feature_columns":cols},MODELS/"anomaly_models.joblib")
    print("Anomaly scores saved. These are unsupervised flags, not confirmed defects.")
