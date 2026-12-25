"""Every heavy element next to everything an ordinary page can hold.

A fast path written for a page of one thing is lost as soon as the page has
two. This writes a page for each pair, draws it, and reports the ones that
fail, take much longer than the heavy element alone, or look different:

    python3 tools/mixed_pages.py target/release/reader-core [--judge OTHER]... [plot|tiles|...]

A judge is another reader with the same command line: file, longest side,
output prefix, page. Needs numpy. Add a row to `N` for every new neighbour.
"""
import argparse
import collections
import os
import re
import subprocess
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('engine')
ap.add_argument('--judge', action='append', default=[])
ap.add_argument('--out', help='keep the pages and pictures here')
ap.add_argument('only', nargs='*', help='heavy elements or neighbours')
args = ap.parse_args()
eng, only = os.path.abspath(args.engine), args.only
D = (args.out or tempfile.mkdtemp()) + '/'
os.makedirs(D, exist_ok=True)


def st(d,s):
    s=s if isinstance(s,bytes) else s.encode('latin1'); return b'<< '+d.encode()+b' /Length %d >>\nstream\n'%len(s)+s+b'\nendstream'
def fl(d,s): return st(d+' /Filter /FlateDecode',zlib.compress(s if isinstance(s,bytes) else s.encode(),1))
FM='/Type /XObject /Subtype /Form /BBox [0 0 400 400]'
def heavy(k):
    """resources by category, content, objects from 20 on"""
    if k=='plot':
        loop='dup mul 0.9 mul 0.05 add dup sin abs add 2 div '*300
        return {'Shading':'/HV << /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 400 0 400] /Function 20 0 R >>'},'/HV sh',{20:st('/FunctionType 4 /Domain [0 400 0 400] /Range [0 1 0 1 0 1]','{ 400 div exch 400 div exch 2 copy mul '+loop+' }')}
    if k=='tiles':
        o={}
        for i in range(9):
            r=f'/Pattern << /P {21+i} 0 R >>' if i<8 else ''
            c='/Pattern cs /P scn 0 0 5 5 re f 5 5 5 5 re f 0.%d 0.4 0.7 rg 5 0 5 5 re f'%(i+1) if i<8 else '1 0 0 rg 0 0 5 10 re f'
            s=40/3**i
            o[20+i]=st(f'/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Matrix [{s/10:.7f} 0 0 {s/10:.7f} 0 0] /Resources << {r} >>',c)
        return {'Pattern':'/HV 20 0 R'},'/Pattern cs /HV scn 0 0 400 400 re f',o
    if k=='graph':
        o={}
        for i in range(9):
            c=' '.join(f'q .5 0 0 .5 {x} {y} cm /F Do Q' for x,y in ((0,0),(200,0),(0,200),(200,200),(100,100)))
            o[20+i]=st(FM+f' /Group << /S /Transparency >> /Resources << /XObject << /F {21+i} 0 R >> >>',c)
        o[29]=st(FM+' /Resources << >>','.1 .3 .8 rg 0 0 400 400 re f .9 .6 .1 rg 50 50 m 350 200 l 200 350 l f')
        return {'XObject':'/HV 20 0 R'},'/HV Do',o
    if k=='mesh':
        n=500; y,x=np.mgrid[0:n,0:n]; a=np.zeros((n*n,7),np.uint8)
        for c,v in ((0,x),(2,y)):
            q=(v*65535//(n-1)).astype('>u2').ravel().view(np.uint8).reshape(-1,2); a[:,c:c+2]=q
        a[:,4]=(x*255//n).ravel(); a[:,5]=(y*255//n).ravel(); a[:,6]=((x//50+y//50)%2*200).ravel()
        return {'Shading':'/HV 20 0 R'},'/HV sh',{20:fl(f'/ShadingType 5 /ColorSpace /DeviceRGB /VerticesPerRow {n} /BitsPerCoordinate 16 /BitsPerComponent 8 /Decode [0 400 0 400 0 1 0 1 0 1]',a.tobytes())}
    if k=='stream':
        r=np.random.default_rng(3); m=250000; p=r.random((m,2))*400; c=r.random((m//5000+1,3))
        ls=[]
        for i,(x,yy) in enumerate(p):
            if i%5000==0: ls.append('%.2f %.2f %.2f rg'%tuple(c[i//5000]))
            ls.append('%.4f %.4f .13 .13 re f'%(x,yy))
        return {},'\n'.join(ls),{}
IM='q 80 0 0 80 300 20 cm BI /W 2 /H 2 /CS /RGB /BPC 8 /F /AHx ID FF000000FF000000FFFFFF00> EI Q'
# name: (resources, before, after, extra page entries, objects, wrapper of the heavy)
N={
 'plain':({},'','1 0 0 rg 10 10 50 50 re f','',{},'%s'),
 'inline image':({},'',IM,'',{},'%s'),
 'outlined text':({},'','BT /F1 60 Tf 1 Tr 1 0 0 RG 2 w 20 30 Td (Abc) Tj 0 Tr ET','',{},'%s'),
 'filled+outlined text':({},'','BT /F1 60 Tf 2 Tr 1 0 0 RG 0 1 0 rg 2 w 20 30 Td (Abc) Tj 0 Tr ET','',{},'%s'),
 'invisible text':({},'','BT /F1 60 Tf 3 Tr 20 30 Td (Abc) Tj 0 Tr ET 1 0 0 rg 10 10 9 9 re f','',{},'%s'),
 'text clip':({},'','q BT /F1 90 Tf 7 Tr 20 30 Td (Abc) Tj ET 1 0 0 rg 0 0 400 80 re f Q','',{},'%s'),
 'state line style':({'ExtGState':'/L << /LW 9 /LC 1 /LJ 1 /ML 4 /D [[20 12] 0] >>'},'','/L gs 1 0 0 RG 20 20 m 300 60 l S','',{},'%s'),
 'state font':({'ExtGState':'/L << /Font [50 0 R 60] >>'},'','/L gs BT 20 30 Td (Abc) Tj ET','',{50:b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'},'%s'),
 'state alpha+style':({'ExtGState':'/L << /LW 9 /ca .5 /CA .5 >>'},'','/L gs 1 0 0 RG 20 20 m 300 60 l S','',{},'%s'),
 'visible layer':({'Properties':'/OC1 50 0 R'},'','/OC /OC1 BDC 1 0 0 rg 10 10 50 50 re f EMC','OCG',{50:b'<< /Type /OCG /Name (On) >>',51:b'<< /Type /OCG /Name (Off) >>'},'%s'),
 'hidden layer':({'Properties':'/OC2 51 0 R'},'','/OC /OC2 BDC 1 0 0 rg 10 10 50 50 re f EMC 0 1 0 rg 80 10 50 50 re f','OCG',{50:b'<< /Type /OCG /Name (On) >>',51:b'<< /Type /OCG /Name (Off) >>'},'%s'),
 'heavy in layer':({'Properties':'/OC1 50 0 R'},'','1 0 0 rg 10 10 50 50 re f','OCG',{50:b'<< /Type /OCG /Name (On) >>',51:b'<< /Type /OCG /Name (Off) >>'},'/OC /OC1 BDC %s EMC'),
 'page group':({},'','1 0 0 rg 10 10 50 50 re f','/Group << /S /Transparency /CS /DeviceRGB /I true >>',{},'%s'),
 'link':({},'','1 0 0 rg 10 10 50 50 re f','/Annots [50 0 R]',{50:b'<< /Type /Annot /Subtype /Link /Rect [10 10 90 40] /Border [0 0 0] /A << /S /URI /URI (http://example.com) >> >>'},'%s'),
 'highlight':({},'','1 0 0 rg 10 10 50 50 re f','/Annots [50 0 R]',{50:b'<< /Type /Annot /Subtype /Square /Rect [100 100 200 200] /C [1 0 0] /BS << /W 6 >> /AP << /N 51 0 R >> >>',51:st('/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>','0 .6 0 rg 0 0 100 100 re f')},'%s'),
 'default rgb':({'ColorSpace':'/DefaultRGB [/CalRGB << /WhitePoint [.9505 1 1.089] /Gamma [2.2 2.2 2.2] /Matrix [.4124 .2126 .0193 .3576 .7152 .1192 .1805 .0722 .9505] >>]'},'','1 0 0 rg 10 10 50 50 re f','',{},'%s'),
 'rotate':({},'','1 0 0 rg 10 10 50 90 re f','/Rotate 90',{},'%s'),
 'crop':({},'','1 0 0 rg 60 60 50 50 re f','/CropBox [40.5 30 360 370]',{},'%s'),
 'user unit':({},'','1 0 0 rg 10 10 50 50 re f','/UserUnit 2',{},'%s'),
 'alpha on heavy':({'ExtGState':'/A << /ca .5 /CA .5 >>'},'0 1 0 rg 0 0 400 400 re f','1 0 0 rg 10 10 50 50 re f','',{},'q /A gs %s Q'),
 'multiply on heavy':({'ExtGState':'/A << /BM /Multiply >>'},'0 1 1 rg 0 0 200 400 re f','1 0 0 rg 10 10 50 50 re f','',{},'q /A gs %s Q'),
 'soft mask on heavy':({'ExtGState':'/A << /SMask << /S /Luminosity /G 50 0 R >> >>'},'0 1 0 rg 0 0 400 400 re f','1 0 0 rg 10 10 50 50 re f','',{50:st(FM+' /Group << /S /Transparency /CS /DeviceGray >> /Resources << >>','.5 g 0 0 400 400 re f 1 g 100 100 200 200 re f')},'q /A gs %s Q'),
 'heavy in form':({},'','1 0 0 rg 10 10 50 50 re f','',{},'FORM'),
 'heavy in group form':({},'','1 0 0 rg 10 10 50 50 re f','',{},'GROUP'),
 'curved clip':({},'0 1 0 rg 0 0 400 400 re f','1 0 0 rg 10 10 50 50 re f','',{},'q 200 10 m 390 200 l 200 390 100 390 10 200 c h W n %s Q'),
 'text as clip of heavy':({},'','1 0 0 rg 10 10 50 50 re f','',{},'q BT /F1 200 Tf 7 Tr 5 100 Td (AbM) Tj ET %s Q'),
 'marked content':({},'','/Span << /ActualText (x) >> BDC 1 0 0 rg 10 10 50 50 re f EMC BX /Foo EX','',{},'/P << /MCID 0 >> BDC %s EMC'),
 'many neighbours':({'ExtGState':'/A << /ca .5 >>'},'',' '.join(f'q /A gs {i%7/7:.2f} .3 .6 rg {i%30*13} {i//30*13} 10 10 re f Q 0 0 0 rg {i%30*13} {i//30*13} 3 3 re f' for i in range(900)),'',{},'%s'),
}
def build(h,n,tag=''):
    res,con,obj=heavy(h); r,bef,aft,extra,o2,wrap=N[n]
    obj=dict(obj); obj.update(o2); r=dict(r)
    if wrap in('FORM','GROUP'):
        obj[60]=st(FM+(' /Group << /S /Transparency >>' if wrap=='GROUP' else '')+' /Resources << '+' '.join(f'/{k} << {v} >>' for k,v in res.items())+' >>',con)
        res={'XObject':'/W 60 0 R'}; con='/W Do'; wrap='%s'
    cat={}
    for d in (res,r,{'Font':'/F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>'}):
        for k,v in d.items(): cat[k]=cat.get(k,'')+' '+v
    oc=''
    if extra=='OCG': oc,extra='/OCProperties << /OCGs [50 0 R 51 0 R] /D << /OFF [51 0 R] >> >>',''
    content=f'q {bef} Q\n{wrap%con}\nq {aft} Q'
    obj[1]=f'<< /Type /Catalog /Pages 2 0 R {oc} >>'.encode(); obj[2]=b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>'
    obj[3]=(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] {extra} /Contents 4 0 R /Resources << '+' '.join(f'/{k} << {v} >>' for k,v in cat.items())+' >> >>').encode()
    obj[4]=fl('',content); out=b'%PDF-1.7\n'; off={}
    for k in sorted(obj): off[k]=len(out); out+=b'%d 0 obj\n'%k+obj[k]+b'\nendobj\n'
    x=len(out); top=max(obj)+1; out+=b'xref\n0 %d\n0000000000 65535 f \n'%top
    for k in range(1,top): out+=b'%010d 00000 n \n'%off[k] if k in off else b'0000000000 00001 f \n'
    out+=b'trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n'%(top,x)
    f=f'{D}{h}-{n}{tag}.pdf'.replace(' ','_').replace('+','_'); open(f,'wb').write(out); return f
def draw(e,f,lim):
    p=f'{f[:-4]}-{os.path.basename(e)}'
    if os.path.exists(p+'_p1.ppm'): os.remove(p+'_p1.ppm')
    try: r=subprocess.run([e,f,'600',p,'1'],capture_output=True,text=True,timeout=lim)
    except subprocess.TimeoutExpired: return None,lim
    m=re.findall(r'"paso":"pagina".*?"s":([\d.]+)',r.stdout)
    if not m or not os.path.exists(p+'_p1.ppm'): return None,-1
    b=open(p+'_p1.ppm','rb').read(); g=re.match(rb'P6\s+(\d+)\s+(\d+)\s+255\s',b); w,h=int(g[1]),int(g[2])
    return np.frombuffer(b,np.uint8,w*h*3,g.end()).reshape(h,w,3).astype(int),float(m[-1])
def blocks(a): h,w=(a.shape[0]//8)*8,(a.shape[1]//8)*8; return a[:h,:w].reshape(h//8,8,w//8,8,3).mean((1,3))
def dist(a,b):
    if a is None or b is None: return None
    h,w=min(a.shape[0],b.shape[0]),min(a.shape[1],b.shape[1]); return round(float((np.abs(blocks(a[:h,:w])-blocks(b[:h,:w])).max(2)>24).mean()),3)
SAME={'inline image','outlined text','filled+outlined text','invisible text','text clip','state line style','state font','state alpha+style','visible layer','hidden layer','heavy in layer','page group','link','heavy in form','heavy in group form','marked content'}
def one(hn):
    h,n=hn; f=build(h,n); a,t=draw(eng,f,6)
    d={} if h in('tiles','graph') else {os.path.basename(j):dist(a,draw(os.path.abspath(j),f,4)[0]) for j in args.judge}
    if h in('tiles','graph') and n in SAME and a is not None:
        q=draw(eng,build(h,'plain','-for-'+n),6)[0]; d={'self':dist(a[:300],q[:300]) if q is not None else None}
    return h,n,t,d
if __name__=='__main__':
    H=['plot','tiles','graph','mesh','stream']; jobs=[(h,n) for h in H for n in N if not only or h in only or n in only]
    base={}
    with ThreadPoolExecutor(5) as ex: rows=list(ex.map(one,jobs))
    for h,n,t,d in rows:
        if n=='plain': base[h]=t; print('BASE',h,t,d)
    for h,n,t,d in rows:
        good=[v for v in d.values() if v is not None]
        flags=[]
        if t<0: flags.append('ERROR')
        elif t>=6: flags.append('TIMEOUT')
        elif t>max(4*base.get(h,t),base.get(h,t)+.4): flags.append('SLOW')
        if good and min(good)>.03: flags.append('DIFF')
        if flags: print(h,'|',n,'|',round(t,2),d,*flags)
    bad=sum(1 for h,n,t,d in rows if t<0 or t>=6)
    print('pages',len(rows),'undrawn',bad)
    raise SystemExit(bad>0)
