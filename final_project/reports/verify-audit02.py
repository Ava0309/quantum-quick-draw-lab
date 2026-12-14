import sys,json,urllib.request
import numpy as np
import gradio as gr
from PIL import Image,ImageDraw
from final_project import demo
from final_project.data import load
from final_project.evaluate_test import restore
for name in ('cnn','qcnn'):
 m,c=restore('final_project/runs/'+name+'-n100-s17');x,y,ids=load('val');p=m(x[:2]);assert p.shape==(2,2)
original=gr.Blocks.launch;captured=[]
def launch(app,**kw):
 captured.append(app);return original(app,**kw,prevent_thread_lock=True)
gr.Blocks.launch=launch;sys.argv=['demo'];demo.main();app=captured[0]
assert urllib.request.urlopen(app.local_url).status==200
predict=next(f.fn for f in app.fns.values() if f.api_name=='predict');clear=next(f.fn for f in app.fns.values() if f.fn and f.fn.__name__=='<lambda>')
assert predict(None,'兩者比較')[-1];assert np.all(clear()[0]==255)
result={}
for shape in ('apple','star'):
 im=Image.new('RGB',(256,256),'white');d=ImageDraw.Draw(im)
 if shape=='apple':d.ellipse((50,65,205,215),outline='black',width=4);d.line((125,65,140,35),fill='black',width=4)
 else:
  pts=[(128+90*(1 if i%2==0 else .4)*np.sin(i*np.pi/5),128-90*(1 if i%2==0 else .4)*np.cos(i*np.pi/5)) for i in range(10)];d.line(pts+[pts[0]],fill='black',width=4)
 r=predict(np.asarray(im),'兩者比較');assert r[0].shape==(16,16) and np.isclose(np.linalg.norm(r[0]),1)
 for p in r[1:3]:assert np.isclose(sum(p.values()),1)
 result[shape]=r[1:3]
print(json.dumps(result));app.close()
