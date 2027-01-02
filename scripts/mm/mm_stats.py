import zipfile,glob,re,collections,json,xml.etree.ElementTree as ET
A='{http://www.abbyy.com/FineReader_xml/FineReader10-schema-v1.xml}'
out=dict(books=0,pages=0,chars=0,pua=0,pua_nobox=0,lines=0,cc200=0,cclow=0,vert=0,horiz=0,sizes=collections.Counter(),empty=0)
for z in sorted(glob.glob('data/raw/*.zip')):
    Z=zipfile.ZipFile(z)
    for n in Z.namelist():
        if not n.endswith('.xml'): continue
        out['books']+=1
        r=ET.fromstring(Z.read(n))
        for p in r.iter(A+'page'):
            out['pages']+=1; out['sizes'][(p.get('width'),p.get('height'),p.get('resolution'))]+=1
            for ln in p.iter(A+'line'):
                out['lines']+=1
                w=int(ln.get('r'))-int(ln.get('l')); h=int(ln.get('b'))-int(ln.get('t'))
                cs=list(ln.iter(A+'charParams'))
                if len(cs)>=3: out['vert' if h>w else 'horiz']+=1
                for c in cs:
                    t=c.text or ''
                    if not t.strip(): out['empty']+=1; continue
                    out['chars']+=1; cc=int(c.get('cc',0))
                    out['cc200']+=cc==200; out['cclow']+=cc<60
                    if any(0xE000<=ord(ch)<=0xF8FF or 0x1100<=ord(ch)<=0x11FF for ch in t): out['pua']+=1
out['sizes']=out['sizes'].most_common(5)
print(json.dumps(out,ensure_ascii=False,default=str))
