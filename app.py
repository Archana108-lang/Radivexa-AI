import base64, io, json, sqlite3
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from engine import decode, analyze, LABELS
ROOT=Path(__file__).parent
app=FastAPI(title='Radivexa AI')
def db():
    c=sqlite3.connect(ROOT/'history.db'); c.execute('CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, modality TEXT, result TEXT)'); return c
@app.get('/')
def home(): return FileResponse(ROOT/'index.html')
@app.post('/analyze')
def scan(file:UploadFile=File(...), modality:str=Form(...)):
    if modality not in LABELS: raise HTTPException(400,'Invalid modality')
    data=file.file.read(20*1024*1024+1)
    if len(data)>20*1024*1024: raise HTTPException(413,'File too large')
    try: im=decode(data,file.filename or ''); result,heat=analyze(im,modality)
    except Exception as e: raise HTTPException(400,'Unable to process image or checkpoint') from e
    with db() as c: c.execute('INSERT INTO scans(modality,result) VALUES (?,?)',(modality,json.dumps(result)))
    if heat:
        b=io.BytesIO(); heat.save(b,format='PNG'); result['heatmap']='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    return result
@app.get('/history')
def history():
    with db() as c: return [{'id':i,'date':d,'modality':m,**json.loads(r)} for i,d,m,r in c.execute('SELECT * FROM scans ORDER BY id DESC LIMIT 100')]
@app.delete('/history/{id}')
def delete(id:int):
    with db() as c: c.execute('DELETE FROM scans WHERE id=?',(id,))
    return {'ok':True}
@app.delete('/history')
def clear():
    with db() as c: c.execute('DELETE FROM scans')
    return {'ok':True}
