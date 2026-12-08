import os; _R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
"""Ham results.json dosyalarından düz tablo üretir. İki kaynak:
 A) core: runs_modal_0306_json/seg_mt_fixed_start_0306 (60 koşu; 2 split x 6 dataset x 5 model; mod=start)
 B) abl : runs/referance_60_split (60 koşu; 3 split x 5 model x 4 mod; dataset=nogravity_w96)"""
import json,glob,os,pandas as pd,numpy as np
CD=_R+'camargo_data/'
OUT=_R+'makale_calismasi/sonuclar/'
def g(r,a,b):
    try: return r['calibration'][a][b]['ece']
    except Exception: return np.nan
def one(f,kaynak):
    r=json.load(open(f)); a=json.load(open(f.replace('results.json','artifacts.json')))
    tc=a['config_snapshot']['train_config']; tm=r['test_metrics']
    d=dict(kaynak=kaynak,yol=f.replace(CD,''),split=tc['split_id'].replace('fixed_','').replace('_','-') if tc['split_id']!='fixed' else '14-4-4',
      dataset=r['dataset'],model=r['model'],mod=tc['transition_label_mode'],norm_tag=tc['normalization_tag'],seed=tc['seed'],
      branch=r['dataset_meta']['branch'],pencere=r['dataset_meta']['window_size'],n_param=r['n_params'],
      egitim_denek=len(a['config_snapshot']['train_subjects']),test_denek=','.join(a['config_snapshot']['test_subjects']),
      test_pencere=r['runtime']['test_windows'],gecikme_ms=r['runtime']['test_latency_ms_per_window'],
      main_f1=tm['main']['macro_f1'],main_acc=tm['main']['accuracy'],main_bal=tm['main']['balanced_accuracy'],main_kappa=tm['main']['kappa'],main_mcc=tm['main']['mcc'],
      trans_f1=tm['trans']['macro_f1'],trans_kappa=tm['trans']['kappa'],
      near_f1=tm['main_boundary_stratified']['near_boundary']['macro_f1'],far_f1=tm['main_boundary_stratified']['far_boundary']['macro_f1'],
      onset100=tm['onset']['tolerance']['100']['f1'] if '100' in tm['onset']['tolerance'] else tm['onset']['tolerance'][100]['f1'],
      onset100_raw=tm['onset_raw']['tolerance']['100']['f1'] if '100' in tm['onset_raw']['tolerance'] else tm['onset_raw']['tolerance'][100]['f1'],
      onset_mae=tm['onset']['timing_mae_ms'],n_gt=tm['onset']['n_gt'],n_pred=tm['onset']['n_pred'],n_pred_raw=tm['onset']['n_pred_raw'],
      ece_main_ham=g(r,'test_uncalibrated','main'),ece_main_kal=g(r,'test_calibrated','main'),
      ece_trans_ham=g(r,'test_uncalibrated','transition'),ece_trans_kal=g(r,'test_calibrated','transition'),
      best_epoch=r.get('best_epoch'),sure_sn=r.get('elapsed_sec'))
    for s,v in tm['main_subject']['per_subject'].items(): d['main_'+s]=v
    for s,v in tm['onset_by_subject'].items():
        t=v['tolerance']; t=t.get('100',t.get(100)); d['onset_'+s]=t['f1']
    return d
rows=[]
for f in glob.glob(CD+'runs_modal_0306_json/seg_mt_fixed_start_0306/**/results.json',recursive=True): rows.append(one(f,'core'))
for f in glob.glob(CD+'runs/referance_60_split/*/run_*/results.json'):
    d=one(f,'abl'); d['split']=f.split('/')[-3]; rows.append(d)
df=pd.DataFrame(rows); df['rf']=df.model=='random_forest'
df.to_csv(OUT+'tum_kosular.csv',index=False)
print(df.groupby(['kaynak','split']).size()); print(df.norm_tag.value_counts()); print(df.seed.value_counts()); print(df.test_denek.value_counts())
