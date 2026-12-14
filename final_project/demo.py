"""Draw first, then classify using completed formal checkpoints."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .evaluate_test import restore

def preprocess(value):
    if value is None or (isinstance(value,dict) and value.get('composite') is None):raise ValueError('請先畫 Apple 或 Star')
    a=np.asarray(value['composite'] if isinstance(value,dict) else value)
    if a.ndim==3:
        rgb=a[:,:,:3].astype(float)
        if a.shape[2]==4:
            alpha=a[:,:,3:4]/255.;rgb=rgb*alpha+255*(1-alpha)
        ink=1-rgb.mean(2)/255.
    else:ink=1-a.astype(float)/255.
    points=np.argwhere(ink>1/255)
    if not len(points):raise ValueError('畫布空白，請先繪圖')
    lo=points.min(0);hi=points.max(0);center=(lo+hi)/2;span=max(float((hi-lo).max()),1.)
    # Same training coordinate map: (position-center)/span*12 + 7.5, at 4x resolution.
    scale=48/span
    image=Image.fromarray(np.uint8(np.clip(ink,0,1)*255))
    raster=image.transform((64,64),Image.Transform.AFFINE,(1/scale,0,center[1]-30/scale,0,1/scale,center[0]-30/scale),resample=Image.Resampling.BICUBIC)
    x=np.asarray(raster.resize((16,16),Image.Resampling.LANCZOS),dtype=float)/255
    norm=np.linalg.norm(x)
    if norm==0:raise ValueError('筆畫太小，請重新繪圖')
    return torch.tensor(x/norm,dtype=torch.float64)[None]

def main():
    import gradio as gr
    ap=argparse.ArgumentParser();ap.add_argument('--cnn-run',default=str(Path(__file__).parent/'runs/cnn-n100-s17'));ap.add_argument('--qcnn-run',default=str(Path(__file__).parent/'runs/qcnn-n100-s17'));a=ap.parse_args();torch.set_num_threads(1)
    models={};messages=[]
    for name,path in [('CNN',a.cnn_run),('QCNN',a.qcnn_run)]:
        try:
            if not path:raise ValueError('未指定 checkpoint')
            model,c=restore(Path(path))
            if c['model']!=name.lower():raise ValueError('模型類型不符')
            models[name]=model
        except (ValueError,OSError,RuntimeError) as e:messages.append(f'{name} 缺少可用模型：{e}')
    def predict(value,choice):
        try:x=preprocess(value)
        except ValueError as e:return None,None,None,str(e)
        outputs=[];status=[]
        for name in ('CNN','QCNN'):
            if choice not in (name,'兩者比較'):outputs.append(None);continue
            if name not in models:outputs.append(None);status.append(f'{name} 缺少已完成訓練的模型');continue
            with torch.no_grad():p=models[name](x)[0].tolist()
            outputs.append(dict(zip(['Apple','Star'],p)))
        return x[0].numpy(),*outputs,'；'.join(status) or '辨識完成'
    with gr.Blocks() as app:
        gr.Markdown('## Apple / Star\n黑筆白底，畫完後按辨識。\n'+'\n'.join(messages))
        canvas=gr.Sketchpad(value=np.full((256,256,3),255,dtype=np.uint8),type='numpy',image_mode='RGB',canvas_size=(256,256),brush=gr.Brush(colors=['#000000'],color_mode='fixed',default_size=2))
        choice=gr.Radio(['CNN','QCNN','兩者比較'],value='兩者比較')
        preview=gr.Image(label='實際 16×16 L2 模型輸入',type='numpy');clear=gr.Button('清除畫布');button=gr.Button('辨識');cnn=gr.Label(label='CNN');qcnn=gr.Label(label='QCNN');status=gr.Textbox(label='狀態')
        clear.click(lambda:(np.full((256,256,3),255,dtype=np.uint8),None,None,None,''),outputs=[canvas,preview,cnn,qcnn,status]);button.click(predict,[canvas,choice],[preview,cnn,qcnn,status],api_name='predict')
    app.launch(server_name='127.0.0.1',share=False)
if __name__=='__main__':main()
