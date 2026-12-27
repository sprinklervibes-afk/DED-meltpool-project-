import argparse, cv2, numpy as np
from pathlib import Path
points=[]
def main():
    ap=argparse.ArgumentParser(description="Draw a polygon around melt pool; ENTER saves mask.")
    ap.add_argument("--image",required=True); ap.add_argument("--output",default="")
    a=ap.parse_args(); img=cv2.imread(a.image)
    if img is None: raise SystemExit("Cannot open image")
    canvas=img.copy(); pts=[]
    def redraw():
        nonlocal canvas
        canvas=img.copy()
        if pts:
            cv2.polylines(canvas,[np.array(pts,dtype=np.int32)],False,(0,255,0),2)
            for p in pts: cv2.circle(canvas,p,3,(0,0,255),-1)
        cv2.imshow("Annotate melt pool | left click points | ENTER save | R reset | ESC cancel",canvas)
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN: pts.append((x,y)); redraw()
    cv2.namedWindow("Annotate melt pool | left click points | ENTER save | R reset | ESC cancel",cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Annotate melt pool | left click points | ENTER save | R reset | ESC cancel",click); redraw()
    while True:
        k=cv2.waitKey(20)&0xFF
        if k==13 and len(pts)>=3: break
        if k==ord('r'): pts.clear(); redraw()
        if k==27: cv2.destroyAllWindows(); return
    mask=np.zeros(img.shape[:2],dtype=np.uint8); cv2.fillPoly(mask,[np.array(pts,dtype=np.int32)],255)
    out=Path(a.output) if a.output else Path("data/masks")/Path(a.image).parent.name/Path(a.image).name
    out.parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(out),mask)
    cv2.destroyAllWindows(); print("Saved:",out)
if __name__=="__main__": main()
