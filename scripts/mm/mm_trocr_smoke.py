import json,zipfile,glob,random,io,re,subprocess,tempfile,os,unicodedata
import xml.etree.ElementTree as ET
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
A='{http://www.abbyy.com/FineReader_xml/FineReader10-schema-v1.xml}'
S=os.environ['S']
test=[json.loads(l)['record_id'] for l in open('data/processed/test.jsonl')]
random.seed(0); books=random.sample(test,5)
zips={n.split('/')[0]:z for z in glob.glob('data/raw/*.zip') for n in zipfile.ZipFile(z).namelist() if n.endswith('.pdf')}
isold=lambda t:any(0xE000<=ord(c)<=0xF8FF or 0x1100<=ord(c)<=0x11FF for c in t)
items=[]
for b in books:
    Z=zipfile.ZipFile(zips[b]); d=tempfile.mkdtemp(dir=S)
    Z.extract(f'{b}/{b}.pdf',d)
    pages=ET.fromstring(Z.read(f'{b}/{b}.xml')).findall(A+'page')
    for pi in random.sample(range(3,len(pages)-1),2):
        subprocess.run(['pdftoppm','-f',str(pi+1),'-l',str(pi+1),'-r','300','-jpeg',f'{d}/{b}/{b}.pdf',f'{d}/p'],check=True)
        im=Image.open(glob.glob(f'{d}/p*.jpg')[0]).convert('RGB')
        for f in glob.glob(f'{d}/p*.jpg'): os.remove(f)
        lines=[l for l in pages[pi].iter(A+'line') if len([c for c in l.iter(A+'charParams') if (c.text or '').strip()])>=8]
        for l in random.sample(lines,min(5,len(lines))):
            cs=[c for c in l.iter(A+'charParams') if (c.text or '').strip()][:16]
            crops=[im.crop([int(c.get(k)) for k in 'ltrb']) for c in cs]
            H=64; crops=[c.resize((max(8,int(c.width*H/c.height)),H)) for c in crops]
            W=sum(c.width for c in crops)+4*len(crops)
            row=Image.new('RGB',(W,H),'white'); x=0
            for c in crops: row.paste(c,(x,0)); x+=c.width+4
            items.append((row,''.join(c.text for c in cs)))
proc=TrOCRProcessor.from_pretrained('team-lucid/trocr-small-korean'); m=VisionEncoderDecoderModel.from_pretrained('team-lucid/trocr-small-korean').eval()
import difflib
def lev(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[j-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
E=N=Eo=No=0; ex=[]
for k,(img,gold) in enumerate(items):
    with torch.no_grad(): out=m.generate(proc(images=img,return_tensors='pt').pixel_values,max_new_tokens=40)
    hyp=re.sub(r'\s','',proc.batch_decode(out,skip_special_tokens=True)[0])
    g=unicodedata.normalize('NFC',gold); E+=lev(hyp,g); N+=len(g)
    old=[c for c in g if isold(c)]; No+=len(old); Eo+=sum(1 for c in old if c not in hyp)
    if k<8: ex.append((g,hyp)); img.save(f'{S}/row{k}.png')
print(json.dumps(dict(lines=len(items),books=books,CER=round(E/N,3),old_chars=No,old_missed=round(Eo/max(No,1),3)),ensure_ascii=False))
for g,h in ex: print('정답',g,'| 출력',h)
