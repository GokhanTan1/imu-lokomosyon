import os; _R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
import pandas as pd,numpy as np,json
from scipy import stats
O=_R+'makale_calismasi/sonuclar/'
d=pd.read_csv(O+'denek_kanal_istatistik.csv'); ses=pd.read_csv(O+'denek_oturum.csv',index_col=0)
def tarih(s):
    p=s.split('_'); y=int(p[2]); y=y+2000 if y<100 else y; return pd.Timestamp(year=y,month=int(p[0]),day=int(p[1]))
ses['tarih']=ses.oturum_ilk.map(tarih); ses['gun']=(ses.tarih-ses.tarih.min()).dt.days
N={}; N['tarih']={s:str(t.date()) for s,t in ses.tarih.items()}
subs=sorted(d.subject.unique())
def mat(kind):
    cols=[c for c in d.columns if c.endswith('_'+kind)]
    w=d.pivot_table(index='subject',columns='aile',values=cols); w.columns=[f'{a}|{b}' for a,b in w.columns]; return w
SPL={'14-4-4':[f'AB{i:02d}' for i in range(6,20)],'16-2-4':[f'AB{i:02d}' for i in range(6,22)],'18-2-2':[f'AB{i:02d}' for i in range(6,22)]+['AB25','AB27']}
TEST=['AB25','AB27','AB28','AB30']
for kind in ['std','mean']:
    w=mat(kind); z=(w-w.mean())/w.std()  # özellik standardizasyonu (22 denek)
    # PCA
    u,s,vt=np.linalg.svd(z.values-z.values.mean(0),full_matrices=False); pc=pd.DataFrame(u[:,:2]*s[:2],index=z.index,columns=['PC1','PC2']); pc['gun']=ses.gun.reindex(pc.index); pc.to_csv(O+f'kayma_pca_{kind}.csv')
    N[f'pca_{kind}_aciklanan']=(s[:2]**2/np.sum(s**2)).round(3).tolist()
    N[f'{kind}_gun_pc1_spearman']=float(stats.spearmanr(pc.PC1,pc.gun)[0]); N[f'{kind}_gun_pc2_spearman']=float(stats.spearmanr(pc.PC2,pc.gun)[0])
    # mesafe: her test deneği için eğitim kümesine en yakın komşu ve ortalama mesafe
    D=pd.DataFrame(np.linalg.norm(z.values[:,None,:]-z.values[None,:,:],axis=2),index=z.index,columns=z.index)
    out={}
    for sp,tr in SPL.items():
        out[sp]={}
        for t in TEST:
            if sp=='18-2-2' and t in('AB25','AB27'): continue
            dd=D.loc[t,tr]; out[sp][t]=dict(en_yakin=dd.idxmin(),min=float(dd.min()),ort=float(dd.mean()))
    N[f'mesafe_{kind}']=out
    # genel: denek ortalama mesafe vs tarih
    N[f'{kind}_ort_mesafe_gun_spearman']=float(stats.spearmanr(D.mean(),ses.gun.reindex(D.index))[0])
    N[f'{kind}_en_yakin_komsu']={s:D.loc[s].drop(s).idxmin() for s in D.index}
    D.round(3).to_csv(O+f'kayma_mesafe_{kind}.csv')
# kanal std'nin tarihle ilişkisi (en çok kayan kanallar)
w=mat('std'); rho={c:float(stats.spearmanr(w[c],ses.gun.reindex(w.index))[0]) for c in w.columns}
N['std_kanal_tarih_rho_top']=dict(sorted(rho.items(),key=lambda kv:-abs(kv[1]))[:8])
# sınıf bileşimi: test denekleri vs eğitim
c=pd.read_csv(O+'denek_sinif_sayisi.csv',index_col=0); cp=c.div(c.sum(1),axis=0)
N['sinif_payi_14_egitim']=cp.loc[SPL['14-4-4']].mean().round(3).to_dict(); N['sinif_payi_test']=cp.loc[TEST].mean().round(3).to_dict()
cp.round(4).to_csv(O+'denek_sinif_payi.csv')
json.dump(N,open(O+'kayma_sayilar.json','w'),indent=1,ensure_ascii=False,default=str)
print(json.dumps(N,indent=1,ensure_ascii=False,default=str))
