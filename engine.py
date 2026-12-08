import io
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
import pydicom
from pydicom.pixels import apply_modality_lut, apply_voi_lut
ROOT=Path(__file__).parent
LABELS={'xray':['Atelectasis','Cardiomegaly','Edema','Effusion','Pneumonia','Pneumothorax'], 'mri':['Glioma','Meningioma','Pituitary tumor','No tumor']}
transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
def decode(data,name):
    if name.lower().endswith(('.dcm', '.dicom')):
        ds=pydicom.dcmread(io.BytesIO(data))
        if int(getattr(ds,'NumberOfFrames',1))!=1 or int(getattr(ds,'SamplesPerPixel',1))!=1: raise ValueError('Only single-frame grayscale DICOM supported')
        a=np.asarray(apply_voi_lut(apply_modality_lut(ds.pixel_array,ds),ds),dtype=float)
        a=(a-a.min())/max(float(a.max()-a.min()),1e-8)
        if ds.PhotometricInterpretation=='MONOCHROME1': a=1-a
        return Image.fromarray((a*255).astype('uint8')).convert('RGB')
    with Image.open(io.BytesIO(data)) as im: return im.convert('RGB')
def build(kind, pretrained=False):

    # Chest X-ray model
    if kind == "xray":

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        model = models.resnet18(weights=weights)

        if pretrained:
            for parameter in model.parameters():
                parameter.requires_grad = False

        model.fc = torch.nn.Linear(
            model.fc.in_features,
            len(LABELS[kind])
        )

        return model, model.layer4[-1]

    # Brain MRI model
    weights = (
        models.MobileNet_V3_Large_Weights.DEFAULT
        if pretrained else None
    )

    model = models.mobilenet_v3_large(
        weights=weights
    )

    if pretrained:
        for parameter in model.parameters():
            parameter.requires_grad = False

    model.classifier[-1] = torch.nn.Linear(
        model.classifier[-1].in_features,
        len(LABELS[kind])
    )

    return model, model.features[-1]

def analyze(im,kind):
    path=ROOT/'models'/f'{kind}.pt'
    if not path.exists(): return {'status':'Model unavailable','scores':{},'report':'No trained checkpoint installed. No clinical inference performed.'},None
    model,layer=build(kind); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); model.eval()
    acts=[]
    def hook(module,inputs,out): acts.append(out)
    h=layer.register_forward_hook(hook)
    try:
        logits=model(transform(im).unsqueeze(0)); probs=(logits.sigmoid() if kind=='xray' else logits.softmax(1))[0]; idx=int(probs.argmax()); grad=torch.autograd.grad(logits[0,idx],acts[0])[0]; cam=(grad.mean((2,3),keepdim=True)*acts[0]).sum(1).relu()[0].detach().numpy(); cam/=max(float(cam.max()),1e-8)
        mask=Image.fromarray((cam*255).astype('uint8')).resize(im.size); a=np.asarray(mask,dtype=float)/255; base=np.asarray(im,dtype=float); red=np.zeros_like(base); red[:,:,0]=255; overlay=Image.fromarray((base*(1-.5*a[:,:,None])+red*.5*a[:,:,None]).astype('uint8'))
        scores={k:round(float(v),4) for k,v in zip(LABELS[kind],probs.detach())}
        return {'status':'Research model output','scores':scores,'report':f'Highest model score: {LABELS[kind][idx]}. Scores are not calibrated diagnostic probabilities. Requires radiologist review.'},overlay
    finally: h.remove()
