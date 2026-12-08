import os; _R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
"""Denekler arası dağılım kayması: clean_csv'den denek x aktivite ailesi kanal istatistikleri, sınıf bileşimi, oturum tarihi."""
import pandas as pd,numpy as np,glob,os,json
from concurrent.futures import ProcessPoolExecutor
CD=_R+'camargo_data/data/clean_csv/'
O=_R+'makale_calismasi/sonuclar/'
CH=['foot','shank','thigh']; AX=['Accel_X','Accel_Y','Accel_Z','Gyro_X','Gyro_Y','Gyro_Z']
COLS=[f'{s}_{a}' for s in CH for a in AX]
def f(p):
    d=pd.read_csv(p,usecols=['subject_id','session_id','activity','segment_type','main_class']+COLS)
    x=d[COLS].values
    return dict(subject=d.subject_id.iloc[0],session=d.session_id.iloc[0],aile=d.activity.iloc[0].split('_')[0],n=len(d),
        sum=x.sum(0),sumsq=(x**2).sum(0),mc=np.bincount(d.main_class.values[d.main_class.values>=0].astype(int),minlength=5))
if __name__=='__main__':
    fs=glob.glob(CD+'*/*/*.csv'); print(len(fs))
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(f,fs,chunksize=40))
    rows=[]; cls=[]; ses=[]
    df=pd.DataFrame([{k:v for k,v in r.items() if k not in('sum','sumsq','mc')} for r in R])
    acc={}
    for r in R:
        k=(r['subject'],r['aile']); a=acc.setdefault(k,[0,0,0]); a[0]+=r['n']; a[1]=a[1]+r['sum']; a[2]=a[2]+r['sumsq']
    for (s,ai),(n,sm,sq) in acc.items():
        m=sm/n; sd=np.sqrt(np.maximum(sq/n-m**2,0))
        rows.append({'subject':s,'aile':ai,'n':n,**{c+'_mean':v for c,v in zip(COLS,m)},**{c+'_std':v for c,v in zip(COLS,sd)}})
    pd.DataFrame(rows).to_csv(O+'denek_kanal_istatistik.csv',index=False)
    mc={}
    for r in R: mc[r['subject']]=mc.get(r['subject'],0)+r['mc']
    pd.DataFrame(mc,index=['LG','RA','RD','SA','SD']).T.sort_index().to_csv(O+'denek_sinif_sayisi.csv')
    ses=df.groupby('subject').agg(oturum_ilk=('session','min'),oturum_son=('session','max'),n_dosya=('n','size'),n_ornek=('n','sum')); ses.to_csv(O+'denek_oturum.csv')
    print(ses); print(pd.read_csv(O+'denek_sinif_sayisi.csv',index_col=0))
