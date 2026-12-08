import os; _R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
O=_R+'makale_calismasi/sonuclar/'; F=_R+'makale_calismasi/sekiller/'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':9,'figure.dpi':110})
df=pd.read_csv(O+'tum_kosular.csv'); core=df[df.kaynak=='core']; abl=df[df.kaynak=='abl']
MC={'random_forest':'#d95f02','lstm':'#7570b3','cnn_lstm':'#1b9e77','tcn':'#e7298a','wavenet':'#66a61e'}; MN={'random_forest':'Random Forest','lstm':'LSTM','cnn_lstm':'CNN-LSTM','tcn':'TCN','wavenet':'WaveNet-lite'}
S=['AB25','AB27','AB28','AB30']
# --- Şekil 1: protokol merdiveni, denek bazında (ablasyon, 20 koşu ortalaması)
fig,ax=plt.subplots(1,2,figsize=(7.4,3.2),gridspec_kw={'width_ratios':[1.35,1]})
x={'14-4-4':0,'16-2-4':1,'18-2-2':2}; col={'AB25':'#1b9e77','AB27':'#d95f02','AB28':'#7570b3','AB30':'#e7298a'}
for d in S:
    ys=[abl[abl.split==s]['main_'+d].mean() for s in x]; xs=[x[s] for s in x]
    m=[not np.isnan(v) for v in ys]
    ax[0].plot(np.array(xs)[m],np.array(ys)[m],'-o',c=col[d],label=d,ms=4)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['14-4-4\n(14 eğitim)','16-2-4\n(16 eğitim)','18-2-2\n(18 eğitim)']); ax[0].set_ylabel('Ana görev makro-F1 (ort., 20 koşu)'); ax[0].set_title('A  Aynı denek, farklı protokol'); ax[0].legend(frameon=False,fontsize=7,loc='lower right',ncol=2)
ax[0].annotate('AB25, AB27 eğitime geçti\n(18-2-2\'de test dışı)',xy=(2,0.80),xytext=(1.05,0.54),fontsize=6.5,arrowprops=dict(arrowstyle='-',lw=.5),color='#555')
for m in MN:
    g=core[core.model==m]; ax[1].plot([0,1],[g[g.split=='14-4-4'].main_f1.mean(),g[g.split=='16-2-4'].main_f1.mean()],'-o',c=MC[m],label=MN[m],ms=4)
ax[1].set_xticks([0,1]); ax[1].set_xticklabels(['14-4-4','16-2-4']); ax[1].set_ylabel('Ana görev makro-F1 (6 veri kümesi ort.)'); ax[1].set_title('B  Çekirdek matris'); ax[1].legend(frameon=False,fontsize=6.5)
fig.tight_layout(); fig.savefig(F+'sek1_protokol_merdiveni.png',dpi=220); plt.close(fig)
# --- Şekil 2: görev ödünleşimi
fig,ax=plt.subplots(1,3,figsize=(7.6,2.9))
for a,(xc,yc,xl,yl,tt) in zip(ax,[('main_f1','trans_f1','Ana görev F1','Geçiş F1','A'),('main_f1','onset100','Ana görev F1','Onset F1@100','B'),('trans_f1','onset100','Geçiş F1','Onset F1@100','C')]):
    for m in MN:
        for sp,mk in [('14-4-4','o'),('16-2-4','s')]:
            g=core[(core.model==m)&(core.split==sp)]; a.scatter(g[xc],g[yc],c=MC[m],marker=mk,s=14,alpha=.8,label=MN[m] if sp=='14-4-4' and tt=='A' else None,edgecolor='none')
    a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(tt+'  '+xl+' – '+yl,fontsize=8)
ax[0].legend(frameon=False,fontsize=6,loc='upper left'); ax[2].text(0.02,0.97,'○ 14-4-4   □ 16-2-4',transform=ax[2].transAxes,va='top',fontsize=6.5)
fig.tight_layout(); fig.savefig(F+'sek2_gorev_odunlesimi.png',dpi=220); plt.close(fig)
# --- Şekil 3: branch ve pencere etkileri (orman grafiği)
b=pd.read_csv(O+'t_branch_pencere.csv'); fig,ax=plt.subplots(1,3,figsize=(7.6,3.2),sharey=True)
KN={'nogravity-gravity':'nogravity − gravity','w128-w64':'w128 − w64','w96-w64':'w96 − w64','w128-w96':'w128 − w96'}; order=list(KN)
for a,(m,t) in zip(ax,[('main_f1','Ana görev F1'),('trans_f1','Geçiş F1'),('onset100','Onset F1@100')]):
    for i,k in enumerate(order[::-1]):
        for j,(sp,c) in enumerate([('14-4-4','#7570b3'),('16-2-4','#1b9e77')]):
            r=b[(b.metrik==m)&(b.karsilastirma==k)&(b.split==sp)].iloc[0]; y=i+(j-.5)*.28
            a.errorbar(r.fark,y,xerr=[[r.fark-r.lo],[r.hi-r.fark]],fmt='o',c=c,ms=3.5,lw=.9,capsize=1.5,label=sp if i==0 else None)
    a.axvline(0,c='k',lw=.6); a.set_title(t); a.set_xlabel('Fark (eşli, %95 bootstrap)')
ax[0].set_yticks(range(4)); ax[0].set_yticklabels([KN[k] for k in order[::-1]]); ax[1].legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout(); fig.savefig(F+'sek3_branch_pencere.png',dpi=220); plt.close(fig)
# --- Şekil 4: zaman referansı modları
t=pd.read_csv(O+'t_abl_split_mod.csv'); fig,ax=plt.subplots(1,3,figsize=(7.6,2.9))
MODS=['center','buffered-center','shifted','start']; w=.2
for a,(m,tt) in zip(ax,[('main_f1','Ana görev F1'),('trans_f1','Geçiş F1'),('onset100','Onset F1@100 (son-işlemli)')]):
    for i,md in enumerate(MODS):
        v=[t[(t.split==s)&(t['mod']==md)][m].iloc[0] for s in ['14-4-4','16-2-4','18-2-2']]; a.bar(np.arange(3)+(i-1.5)*w,v,w,label=md,color=['#bbb','#999','#777','#1b9e77'][i])
    a.set_xticks(range(3)); a.set_xticklabels(['14-4-4','16-2-4','18-2-2']); a.set_title(tt,fontsize=8)
ax[0].legend(frameon=False,fontsize=6.5,loc='lower right'); ax[0].set_ylim(.4,.9); ax[1].set_ylim(.25,.8)
fig.tight_layout(); fig.savefig(F+'sek4_zaman_referansi.png',dpi=220); plt.close(fig)
# --- Şekil 5: onset ham vs son-işlem
p=pd.read_csv(O+'t_onset_postproc.csv'); fig,ax=plt.subplots(1,2,figsize=(7,2.9))
ms=list(MN); xx=np.arange(5)
ax[0].bar(xx-.2,p.set_index('model').loc[ms].onset_ham,.4,label='ham',color='#bbb'); ax[0].bar(xx+.2,p.set_index('model').loc[ms].onset_post,.4,label='son-işlemli',color='#1b9e77'); ax[0].set_xticks(xx); ax[0].set_xticklabels([MN[m] for m in ms],rotation=20); ax[0].set_ylabel('Onset F1@100 (çekirdek, ort.)'); ax[0].legend(frameon=False); ax[0].set_title('A  Son-işlemin etkisi')
pp=p.set_index('model').loc[ms]; ax[1].bar(xx-.27,pp.npred_ham,.27,label='tahmin (ham)',color='#bbb'); ax[1].bar(xx,pp.npred_post,.27,label='tahmin (son-işlemli)',color='#1b9e77'); ax[1].bar(xx+.27,pp.ngt,.27,label='gerçek olay',color='#d95f02'); ax[1].set_xticks(xx); ax[1].set_xticklabels([MN[m] for m in ms],rotation=20); ax[1].set_ylabel('Onset olayı sayısı'); ax[1].legend(frameon=False,fontsize=6.5); ax[1].set_title('B  Olay sayıları')
fig.tight_layout(); fig.savefig(F+'sek5_onset_sonisleme.png',dpi=220); plt.close(fig)
# --- Şekil 6: denekler arası kayma
pc=pd.read_csv(O+'kayma_pca_std.csv',index_col=0); ses=pd.read_csv(O+'denek_oturum.csv',index_col=0)
G={'14-4-4':[f'AB{i:02d}' for i in range(6,20)]}; role={}
for s in pc.index:
    n=int(s[2:]); role[s]='eğitim (AB06–19)' if n<=19 else ('14-4-4 doğrulama → 16-2-4\'te eğitim' if s in('AB20','AB21') else ('doğrulama (AB23, AB24)' if s in('AB23','AB24') else 'test'))
RC={'eğitim (AB06–19)':'#888','14-4-4 doğrulama → 16-2-4\'te eğitim':'#1b9e77','doğrulama (AB23, AB24)':'#7570b3','test':'#d95f02'}
fig,ax=plt.subplots(1,2,figsize=(7.6,3.3))
for r,c in RC.items():
    g=[s for s in pc.index if role[s]==r]; ax[0].scatter(pc.loc[g,'PC1'],pc.loc[g,'PC2'],c=c,s=26,label=r)
for s in pc.index: ax[0].annotate(s[2:],(pc.loc[s,'PC1'],pc.loc[s,'PC2']),fontsize=6,xytext=(2,2),textcoords='offset points')
ax[0].set_xlabel('PC1 (%48,8)'); ax[0].set_ylabel('PC2 (%14,7)'); ax[0].set_title('A  Denek × kanal-std uzayı'); ax[0].legend(frameon=False,fontsize=6,loc='lower left')
w=pd.read_csv(O+'denek_kanal_istatistik.csv'); q=w[(w.aile=='levelground')].set_index('subject')['thigh_Accel_Z_std']
tar=pd.to_datetime(pd.Series({s:ses.loc[s,'oturum_ilk'] for s in ses.index}).map(lambda s:pd.Timestamp(year=(int(s.split('_')[2]) if int(s.split('_')[2])>100 else 2000+int(s.split('_')[2])),month=int(s.split('_')[0]),day=int(s.split('_')[1]))))
for r,c in RC.items():
    g=[s for s in q.index if role[s]==r]; ax[1].scatter(tar[g],q[g],c=c,s=26)
for s in q.index: ax[1].annotate(s[2:],(tar[s],q[s]),fontsize=6,xytext=(2,2),textcoords='offset points')
ax[1].set_xlabel('Kayıt tarihi'); ax[1].set_ylabel('Uyluk ivme-Z std (düz zemin)'); ax[1].set_title('B  Tarihle kayma (ρ≈0,69)'); ax[1].tick_params(axis='x',rotation=30)
fig.tight_layout(); fig.savefig(F+'sek6_denek_kaymasi.png',dpi=220); plt.close(fig)
print('tamam')
E=1
