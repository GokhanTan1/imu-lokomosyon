import os; _R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
import pandas as pd,numpy as np,json,itertools
from scipy import stats
O=_R+'makale_calismasi/sonuclar/'
df=pd.read_csv(O+'tum_kosular.csv'); N={}
rng=np.random.default_rng(20260610)
def bci(x,B=10000):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    m=[rng.choice(x,len(x)).mean() for _ in range(B)]; return float(np.mean(x)),float(np.percentile(m,2.5)),float(np.percentile(m,97.5))
def wil(x):
    x=np.asarray(x,float); 
    try: return float(stats.wilcoxon(x).pvalue)
    except Exception: return np.nan
core=df[df.kaynak=='core'].copy(); abl=df[df.kaynak=='abl'].copy()
# ---- 0. bütünlük
N['n_core']=len(core); N['n_abl']=len(abl)
N['core_test_pencere_min']=int(core.test_pencere.min())
N['abl_main_RF_mod_degiskenligi']=float(abl[abl.rf].groupby('split').main_f1.agg(lambda s:s.max()-s.min()).max())  # RF main modlar arası aynı mı
# ---- 1. split düzeyi (core): 14-4-4 vs 16-2-4 eşli (dataset x model)
M=['main_f1','trans_f1','onset100','onset100_raw','onset_mae','main_kappa']
sp=core.groupby('split')[M].mean(); N['core_split_ort']=sp.round(4).to_dict('index'); sp.to_csv(O+'t_core_split.csv')
p=core.pivot_table(index=['dataset','model'],columns='split',values=M)
res={}
for m in M:
    d=(p[(m,'16-2-4')]-p[(m,'14-4-4')]).values; mean,lo,hi=bci(d)
    res[m]=dict(fark=mean,lo=lo,hi=hi,p_wilcoxon=wil(d),n_pozitif=int((d>0).sum()),n=len(d))
N['core_16_vs_14']=res
# model bazlı fark (5 model, 6 dataset her biri)
mm=[]
for mod,g in core.groupby('model'):
    pp=g.pivot_table(index='dataset',columns='split',values=['main_f1','trans_f1','onset100'])
    mm.append(dict(model=mod,main_14=g[g.split=='14-4-4'].main_f1.mean(),main_16=g[g.split=='16-2-4'].main_f1.mean(),trans_14=g[g.split=='14-4-4'].trans_f1.mean(),trans_16=g[g.split=='16-2-4'].trans_f1.mean(),on_14=g[g.split=='14-4-4'].onset100.mean(),on_16=g[g.split=='16-2-4'].onset100.mean(),n_param=g.n_param.iloc[0]))
pd.DataFrame(mm).round(4).to_csv(O+'t_core_model.csv',index=False)
# ---- 2. denek düzeyi: aynı denekler, eşli, split etkisi
S=['AB25','AB27','AB28','AB30']
sub=[]
for k,g in [('core',core),('abl_center',abl[abl['mod']=='center']),('abl_start',abl[abl['mod']=='start'])]:
    for s,gg in g.groupby('split'):
        for d in S:
            c='main_'+d
            if gg[c].notna().any(): sub.append(dict(kume=k,split=s,denek=d,main_f1=gg[c].mean(),onset100=gg['onset_'+d].mean(),n=int(gg[c].notna().sum())))
sub=pd.DataFrame(sub); sub.to_csv(O+'t_denek.csv',index=False)
# AB28/AB30 üzerinde üç split karşılaştırması (ablasyon, tüm modlar, DL modeller + RF)
a2=abl[abl['mod'].isin(['center','start','buffered-center','shifted'])]
lad={}
for s,g in a2.groupby('split'):
    lad[s]={d:float(g['main_'+d].mean()) for d in S if g['main_'+d].notna().any()}
N['abl_denek_main']=lad
# denek başına: ek eğitim denekleri etkisi (16-2-4 - 14-4-4) ve (18-2-2 - 16-2-4 AB28/30'da)
def pairdiff(g1,g2,d):
    x=g1.pivot_table(index=['model','mod'],values='main_'+d); y=g2.pivot_table(index=['model','mod'],values='main_'+d); return (y-x).dropna().iloc[:,0].values
dd={}
for d in S:
    v=pairdiff(a2[a2.split=='14-4-4'],a2[a2.split=='16-2-4'],d); dd['16v14_'+d]=bci(v)+(wil(v),len(v))
for d in ['AB28','AB30']:
    v=pairdiff(a2[a2.split=='16-2-4'],a2[a2.split=='18-2-2'],d); dd['18v16_'+d]=bci(v)+(wil(v),len(v))
    v=pairdiff(a2[a2.split=='14-4-4'],a2[a2.split=='18-2-2'],d); dd['18v14_'+d]=bci(v)+(wil(v),len(v))
N['denek_etki_abl']=dd
# ---- 3. model karşılaştırması (core, 12 blok = 2 split x 6 dataset): ortalama sıra + Wilcoxon eşli
mods=['random_forest','lstm','cnn_lstm','tcn','wavenet']
out=[]
for m in ['main_f1','trans_f1','onset100']:
    pv=core.pivot_table(index=['split','dataset'],columns='model',values=m)
    rk=pv.rank(axis=1,ascending=False).mean()
    fr=stats.friedmanchisquare(*[pv[x] for x in mods])
    N['friedman_'+m]=dict(chi2=float(fr.statistic),p=float(fr.pvalue),ortalama_sira=rk.round(2).to_dict(),n_blok=len(pv))
    for a,b in itertools.combinations(mods,2):
        d=(pv[a]-pv[b]).values; out.append(dict(metrik=m,a=a,b=b,fark=d.mean(),n_a_ustun=int((d>0).sum()),n=len(d),p=wil(d)))
pd.DataFrame(out).round(4).to_csv(O+'t_model_ciftleri.csv',index=False)
# ---- 4. branch ve pencere (core), model-eşli
br=[]
for sps in ['14-4-4','16-2-4']:
    for m in ['main_f1','trans_f1','onset100']:
        g=core[core.split==sps]; pv=g.pivot_table(index=['model','pencere'],columns='branch',values=m); d=(pv['nogravity']-pv['gravity']).values
        mean,lo,hi=bci(d); br.append(dict(split=sps,metrik=m,karsilastirma='nogravity-gravity',fark=mean,lo=lo,hi=hi,p=wil(d),n=len(d)))
        pv=g.pivot_table(index=['model','branch'],columns='pencere',values=m)
        for a,b in [(128,64),(96,64),(128,96)]:
            d=(pv[a]-pv[b]).values; mean,lo,hi=bci(d); br.append(dict(split=sps,metrik=m,karsilastirma=f'w{a}-w{b}',fark=mean,lo=lo,hi=hi,p=wil(d),n=len(d)))
pd.DataFrame(br).round(4).to_csv(O+'t_branch_pencere.csv',index=False)
# DL-only (RF hariç) branch etkisi: transition için
d=core[~core.rf]; 
# ---- 5. görev ödünleşimi: Spearman (DL modeller, core)
tr={}
for sps,g in core[~core.rf].groupby('split'):
    tr[sps]=dict(main_trans=float(stats.spearmanr(g.main_f1,g.trans_f1)[0]),main_onset=float(stats.spearmanr(g.main_f1,g.onset100)[0]),trans_onset=float(stats.spearmanr(g.trans_f1,g.onset100)[0]),n=len(g))
N['spearman_dl']=tr
rf=core[core.rf]; N['rf_trans_onset']={s:dict(trans=float(g.trans_f1.mean()),onset=float(g.onset100.mean()),main=float(g.main_f1.mean())) for s,g in rf.groupby('split')}
# ---- 6. onset: ham vs post-processing
po=core.groupby('model').agg(onset_post=('onset100','mean'),onset_ham=('onset100_raw','mean'),npred_ham=('n_pred_raw','mean'),npred_post=('n_pred','mean'),ngt=('n_gt','mean'),mae=('onset_mae','mean'))
po['oran_post_ham']=po.onset_post/po.onset_ham; po.round(4).to_csv(O+'t_onset_postproc.csv'); 
d=(core.onset100-core.onset100_raw).values; N['postproc_fark']=bci(d)+(wil(d),)
N['n_pred_ham_ort']=float(core.n_pred_raw.mean()); N['n_pred_post_ort']=float(core.n_pred.mean()); N['n_gt_ort']=float(core.n_gt.mean())
# MAE ile onset F1 ilişkisi
N['mae_onset_spearman']=float(stats.spearmanr(core.onset_mae,core.onset100)[0])
low=core[core.onset100<0.1]; N['mae_dusuk_f1_kosu']=dict(n=len(low),mae_ort=float(low.onset_mae.mean()),mae_sifir=int((low.onset_mae==0).sum()))
# ---- 7. sınır yakınlığı
core['sinir_dusus']=core.far_f1-core.near_f1
N['sinir_dusus']={s:float(g.sinir_dusus.mean()) for s,g in core.groupby('split')}
N['sinir_dusus_model']={m:float(g.sinir_dusus.mean()) for m,g in core.groupby('model')}
# ---- 8. kalibrasyon (DL)
dl=core[~core.rf]; N['ece_main']=dict(ham=float(dl.ece_main_ham.mean()),kal=float(dl.ece_main_kal.mean())); N['ece_trans']=dict(ham=float(dl.ece_trans_ham.mean()),kal=float(dl.ece_trans_kal.mean()))
# ---- 9. zaman referansı ablasyonu (referance_60: 3 split x 5 model x 4 mod), mod etkisi center'a göre eşli
ab=[]
for m in ['main_f1','trans_f1','onset100','onset100_raw','onset_mae']:
    pv=abl.pivot_table(index=['split','model'],columns='mod',values=m)
    for md in ['start','buffered-center','shifted']:
        d=(pv[md]-pv['center']).values; mean,lo,hi=bci(d); ab.append(dict(metrik=m,mod=md,fark_vs_center=mean,lo=lo,hi=hi,p=wil(d),n_pozitif=int((d>0).sum()),n=len(d),grup='tum'))
        pvd=pv[~pv.index.get_level_values('model').isin(['random_forest'])]; d=(pvd[md]-pvd['center']).values; mean,lo,hi=bci(d); ab.append(dict(metrik=m,mod=md,fark_vs_center=mean,lo=lo,hi=hi,p=wil(d),n_pozitif=int((d>0).sum()),n=len(d),grup='yalniz_DL'))
pd.DataFrame(ab).round(4).to_csv(O+'t_zaman_referansi.csv',index=False)
t=abl.groupby(['split','mod'])[['main_f1','trans_f1','onset100','onset_mae']].mean().round(4); t.to_csv(O+'t_abl_split_mod.csv')
N['abl_split_mod_center_main']=abl[abl['mod']=='center'].groupby('split').main_f1.mean().round(4).to_dict()
N['abl_split_mod_center_trans']=abl[abl['mod']=='center'].groupby('split').trans_f1.mean().round(4).to_dict()
# gürültü tabanı: DL modellerde main_f1'in mod boyunca değişimi (ana etiket aynı; yalnız transition etiketi/rastgelelik değişiyor)
nz=abl[~abl.rf].groupby(['split','model']).main_f1.agg(['std','min','max']); nz['aralik']=nz['max']-nz['min']
N['main_f1_mod_std_DL']=dict(ort_std=float(nz['std'].mean()),max_aralik=float(nz.aralik.max()),ort_aralik=float(nz.aralik.mean()))
nz.round(4).to_csv(O+'t_gurultu_tabani.csv')
# start modu için: onset kazancı DL ve RF
# ---- 10. RF/DL ana görev (core) ve ana-görev F1 en iyi 'baskın' model
N['core_model_ort']={m:dict(main=float(g.main_f1.mean()),trans=float(g.trans_f1.mean()),onset=float(g.onset100.mean())) for m,g in core.groupby('model')}
# ---- 11. 0406 raporu ile örtüşme kontrolü
N['rapor_0406_kontrol']=dict(main_14=float(core[core.split=='14-4-4'].main_f1.mean()),main_16=float(core[core.split=='16-2-4'].main_f1.mean()),trans_14=float(core[core.split=='14-4-4'].trans_f1.mean()),trans_16=float(core[core.split=='16-2-4'].trans_f1.mean()),on_14=float(core[core.split=='14-4-4'].onset100.mean()),on_16=float(core[core.split=='16-2-4'].onset100.mean()))
# ---- 12. aynı denek + aynı mimari: core'da (dataset,model) aynı, iki split; denek ışığında 16-2-4'ün her denekte kazancı
cs=[]
for d in S:
    p=core.pivot_table(index=['dataset','model'],columns='split',values='main_'+d); v=(p['16-2-4']-p['14-4-4']).values; cs.append(dict(denek=d,main_14=float(p['14-4-4'].mean()),main_16=float(p['16-2-4'].mean()),fark=float(v.mean()),n_pozitif=int((v>0).sum()),n=len(v)))
pd.DataFrame(cs).round(4).to_csv(O+'t_core_denek.csv',index=False)
json.dump(N,open(O+'sayilar.json','w'),indent=1,default=float,ensure_ascii=False)
print(json.dumps(N,indent=1,default=float,ensure_ascii=False)[:9000])
