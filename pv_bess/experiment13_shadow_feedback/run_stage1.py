"""Run Stage 1 on original T1 data, preserving six baseline controllers.
Run from pv_bess. No fallback to legacy example_data.
"""
from pathlib import Path
import sys
import argparse
import json
import subprocess
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiment5_regime_aware'))
from run_baseline_seasonal_audit import (STARTS, CONTROLLERS, select_blocks,
    fit_for_block, cache_day, make_agent, MeteredEpisode, run_episode, Trace,
    TracedAgent, plain, VintageFeatureSpace, make_task_env, load_protocol)
from feedback import attach_feedback

def frozen_spreads(env, train_dates):
    """Use only the previously selected, embargoed training days.
    At D1, no current-day ID/imbalance realization is used.
    """
    lookup={env.day_date(i):i for i in range(env.num_days)}
    rows=[]
    for date in train_dates:
        i=env.day_start_index(lookup[date]); s=slice(i,i+96)
        rows.append(np.stack([env._idp[s]-env._dam[s],env._imb[s]-env._dam[s]]))
    arr=np.asarray(rows,float)
    if arr.ndim!=3 or arr.shape[1:]!=(2,96) or not np.isfinite(arr).all():
        raise ValueError('Historical forecast training data invalid')
    return np.median(arr,axis=0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seeds',type=int,default=1)
    parser.add_argument('--alpha',type=float,default=.5)
    parser.add_argument('--dam-reference',action='store_true',help='Zero historical spreads ablation')
    parser.add_argument('--xlsx',type=Path,default=ROOT/'data/manakidis/System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    protocol=load_protocol(ROOT/'configs/journal.yaml')
    env=make_task_env('T1-Nominal',protocol=protocol)
    if not (env.episode_len==96 and np.isclose(env.market.dt_h,.25) and
            env.intraday_gate_steps==env.intraday_block_steps==4 and env.options.settlement=='v2'):
        raise ValueError('Requires native T1 96-slot protocol')
    seeds=protocol['episode']['activation_seeds'][:args.seeds]
    if not seeds or len(seeds)!=args.seeds: raise ValueError('Invalid seeds')
    fs=VintageFeatureSpace(env,96,args.xlsx)
    blocks=select_blocks(env,STARTS)
    excluded={d for ds in blocks.values() for d in ds}
    if args.smoke: blocks={'summer':blocks['summer'][:1]}
    args.out.mkdir(parents=True,exist_ok=False)
    names=(*CONTROLLERS,'two_pass_point')
    target=float(protocol['episode']['soc_init'])
    manifest=dict(complete=False,alpha=args.alpha,dam_reference=args.dam_reference,
        controllers=names,seeds=seeds,blocks={s:[env.day_date(d) for d in ds] for s,ds in blocks.items()},
        note='T1 benchmark DAM/capacity information; deterministic frozen forecast LP, zero future activation; not causal stochastic recourse',fit={})
    try: manifest['commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError): manifest['commit']=None
    def save(obj,path): path.write_text(json.dumps(plain(obj),indent=2,allow_nan=False),encoding='utf-8')
    save(manifest,args.out/'manifest.json')
    rows=[]
    for season,days in blocks.items():
        clf,delta,value,meta=fit_for_block(env,fs,protocol,days,excluded)
        spreads=frozen_spreads(env,meta['train_dates'])
        if args.dam_reference: spreads[:]=0
        meta.update(id_spread=spreads[0],imbalance_spread=spreads[1])
        manifest['fit'][season]=meta
        save(manifest,args.out/'manifest.json')
        caches={d:cache_day(fs,clf,delta,env,d) for d in days}
        for seed in seeds:
            for name in names:
                soc=target
                for day in days:
                    folder=args.out/season/env.day_date(day)/f'{name}_seed{seed}'
                    folder.mkdir(parents=True)
                    agent=make_agent('original_joint' if name=='two_pass_point' else name,
                                     env,fs,caches[day],[],[],value,target)
                    if name=='two_pass_point': attach_feedback(agent,*spreads,alpha=args.alpha)
                    monitored=MeteredEpisode(env,True)
                    with Trace(folder,agent,env) as trace:
                        result=run_episode(monitored,TracedAgent(agent,trace),day,seed,soc)
                    if len(monitored.records)!=96: raise RuntimeError('Incomplete episode')
                    result.update(monitored.totals)
                    result.update(controller=name,season=season,initial_soc=soc,
                        inventory_adjusted_eur=result['profit_eur']+value*env.plant.battery.e_max_kwh*(result['final_soc']-soc))
                    if name=='two_pass_point':
                        save(agent.feedback_log,folder/'feedback.json')
                        result['feedback_status']=agent.feedback_log['status']
                    pd.DataFrame(monitored.records).to_csv(folder/'executed_steps.csv',index=False)
                    save(result,folder/'daily_metrics.json')
                    rows.append(result); soc=float(result['final_soc'])
                    pd.DataFrame(rows).to_csv(args.out/'daily_metrics.csv',index=False)
                    print(season,env.day_date(day),seed,name,result['profit_eur'],result.get('feedback_status',''),flush=True)
    daily=pd.DataFrame(rows)
    metrics=[k for k in ('profit_eur','inventory_adjusted_eur','absolute_imbalance_kwh',
        'dam_eur','id_eur','afrr_capacity_eur','afrr_activation_eur','imbalance_eur',
        'degradation_eur','penalties_eur','shortfall_mwh','throughput_kwh','curtailed_kwh') if k in daily]
    daily.groupby(['season','activation_seed','controller'])[metrics].sum().to_csv(args.out/'block_metrics.csv')
    daily.groupby(['activation_seed','controller'])[metrics].sum().to_csv(args.out/'total_metrics.csv')
    # Matched controller comparisons. Daily differences after day one are
    # continuation-path differences, not same-state one-step causal effects.
    keys=['season','date','activation_seed']
    cols=keys+['initial_soc','final_soc']+metrics
    pair=daily[daily.controller=='two_pass_point'][cols].merge(
        daily[daily.controller=='original_joint'][cols],on=keys,
        suffixes=('_feedback','_reference'),validate='one_to_one')
    pair['same_initial_soc']=np.isclose(pair.initial_soc_feedback,pair.initial_soc_reference,atol=1e-8,rtol=0)
    for k in metrics: pair[k+'_delta']=pair[k+'_feedback']-pair[k+'_reference']
    pair.to_csv(args.out/'paired_daily.csv',index=False)
    if args.alpha==0:
        for k in metrics:
            np.testing.assert_allclose(pair[k+'_feedback'],pair[k+'_reference'],rtol=1e-7,atol=1e-5,err_msg=k)
        np.testing.assert_allclose(pair.final_soc_feedback,pair.final_soc_reference,atol=1e-7,rtol=0)
        manifest['alpha_zero_metric_parity']=True
    manifest['complete']=True;save(manifest,args.out/'manifest.json')

if __name__=='__main__': main()
