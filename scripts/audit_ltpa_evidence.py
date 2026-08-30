"""Independently cross-check saved LTPA tables and materialize delivery aliases."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokag.cache import load_record


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_close(a, b):
    assert np.isfinite(float(a)) and np.isfinite(float(b))
    assert np.isclose(float(a), float(b), atol=1e-10, rtol=1e-9), (a, b)


def audit(name, metrics_path, rescue_path, bootstrap_path, n):
    main = read_csv(metrics_path)
    assert len(main) == n and len({r['sample_id'] for r in main}) == n
    assert all(r['status'] == 'valid' for r in main)
    by_id = {r['sample_id']: r for r in main}
    single = read_csv(rescue_path / 'oracle_single.csv')
    pairs = read_csv(rescue_path / 'oracle_pair.csv')
    inc = read_csv(rescue_path / 'oracle_inclusion.csv')
    regrets = read_csv(rescue_path / 'selection_regret.csv')
    for rows in (single, pairs, inc, regrets):
        assert len(rows) == n and {r['sample_id'] for r in rows} == set(by_id)
    s = json.loads((rescue_path / 'summary.json').read_text())
    misses = {r['sample_id'] for r in single if r['top1_index'] != r['oracle_single_index']}
    included = {r['sample_id'] for r in inc if int(r['oracle_single_index']) in json.loads(r['ltpa_indices'])}
    contains = {r['sample_id'] for r in inc if int(r['top1_index']) in json.loads(r['ltpa_indices'])}
    rescued = {sid for sid in misses & included if float(by_id[sid]['adjacent2_NSS']) > float(by_id[sid]['spatial_top1_NSS']) + 1e-12}
    for field, actual in [('num_samples', n), ('num_oracle_hits', n-len(misses)), ('num_misselection_cases', len(misses)), ('num_oracle_included_all', len(included)), ('num_oracle_included_on_misselection',len(misses&included)), ('num_ltpa_contains_top1',len(contains)), ('num_successful_rescues',len(rescued))]:
        assert s[field] == actual, (field, s[field], actual)
    check_close(s['token_rescue_rate'], len(rescued)/len(misses))
    assert {r['sample_id'] for r in read_csv(rescue_path/'successful_rescues.csv')} == rescued
    assert {r['sample_id'] for r in read_csv(rescue_path/'failed_rescues.csv')} == misses-rescued
    for rows in (single, pairs):
        for r in rows:
            check_close(r['top1_NSS'], by_id[r['sample_id']]['spatial_top1_NSS'])
            if 'ltpa_NSS' in r:
                check_close(r['ltpa_NSS'], by_id[r['sample_id']]['adjacent2_NSS'])
    better = read_csv(rescue_path/'better_token_inclusion.csv')
    assert {r['sample_id'] for r in better} == contains
    better_ids = {r['sample_id'] for r in better if float(r['neighbor_NSS']) > float(r['top1_NSS'])+1e-12}
    assert len(better_ids) == s['num_better_token_inclusions']
    check_close(s['better_token_inclusion_rate_on_misselection'],len(better_ids&misses)/len(contains&misses))
    stats = json.loads(Path(bootstrap_path).read_text())
    assert stats['num_samples'] == n and stats['bootstrap_iterations'] == 50000 and stats['seed']==42
    deltas=[]
    for metric in ('KLD','SIM','NSS'):
        a=np.array([float(r['spatial_top1_'+metric]) for r in main])
        b=np.array([float(r['adjacent2_'+metric]) for r in main])
        d=b-a
        assert np.isfinite(a).all() and np.isfinite(b).all()
        deltas.append(d)
        st=stats['metrics'][metric]
        check_close(a.mean(),st['top1_mean']); check_close(b.mean(),st['ltpa_mean'])
        check_close(d.mean(),st['observed_delta']); check_close(d.mean()/d.std(ddof=1),st['cohen_dz'])
        ties=np.isclose(d,0,rtol=0,atol=1e-12)
        wins=int(np.sum((d<0 if metric=='KLD' else d>0)&~ties))
        losses=int(np.sum(~ties))-wins
        assert (wins,losses,int(ties.sum()))==(st['wins'],st['losses'],st['ties'])
        check_close(binomtest(wins,wins+losses).pvalue,st['sign_test_p'])
        w=wilcoxon(d,zero_method='wilcox',alternative='two-sided')
        check_close(w.statistic,st['wilcoxon_stat'])
        # SciPy versions may choose different exact/approximate p-value algorithms.
        assert abs(w.pvalue-st['wilcoxon_p']) < 0.001
    # Independent shared-index bootstrap, in a different batch size.
    matrix=np.array(deltas).T
    rng=np.random.default_rng(42)
    boot=np.concatenate([matrix[rng.integers(n,size=(500,n))].mean(axis=1) for _ in range(100)])
    for i,metric in enumerate(('KLD','SIM','NSS')):
        st=stats['metrics'][metric]
        check_close(boot[:,i].mean(),st['bootstrap_mean'])
        check_close(np.percentile(boot[:,i],2.5),st['ci_low'])
        check_close(np.percentile(boot[:,i],97.5),st['ci_high'])
    cache=Path(metrics_path).parent/'cache'
    paths=list(cache.glob('*.npz'))
    assert len(paths)==n
    for p in paths:
        r=load_record(p,expected_fingerprint=s['cache_fingerprint'])
        assert r.sample_id in by_id
    zeros={r['sample_id'] for r in main if r.get('zero_ground_truth')=='True'}
    error=read_csv(rescue_path/'error_cases.csv')
    result={
        'dataset':name,'num_samples':n,'cache_records_validated':len(paths),'zero_ground_truths':sorted(zeros),
        'index_misses':len(misses),'positive_NSS_regret':sum(float(r['NSS_regret'])>1e-12 for r in regrets),
        'rescued':len(rescued),'failed_rescue':len(misses-rescued),
        'nonzero_gt_misses':len(misses-zeros),'nonzero_gt_rescue_rate':len(rescued-zeros)/len(misses-zeros),
        'error_subset':{'n':len(error), **{k:float(np.mean([float(r[k]) for r in error])) for k in ('top1_NSS','ltpa_NSS','oracle_single_NSS','oracle_pair_NSS')}, 'oracle_hits':sum(r['oracle_hit']=='True' for r in error)},
        'nonzero_gt_means':{k:float(np.mean([float(r[k]) for r in main if r['sample_id'] not in zeros])) for k in ('spatial_top1_KLD','spatial_top1_SIM','spatial_top1_NSS','adjacent2_KLD','adjacent2_SIM','adjacent2_NSS')},
        'checks':'IDs, finite metrics, bootstrap seed42/50k, means, sign/Wilcoxon/dz, inclusion/rescue denominators, cache validation passed',
    }
    return result


def main():
    output=Path('results/evidence_audit')
    output.mkdir(parents=True,exist_ok=True)
    reports=[audit('AGD20K Unseen',Path('results/main/metrics.csv'),Path('results/token_rescue'),Path('results/statistics/agd20k_unseen_bootstrap.json'),540),audit('HICO-IIF',Path('results/hico_iif/metrics.csv'),Path('results/hico_iif_token_rescue'),Path('results/hico_iif/hico_iif_bootstrap.json'),316)]
    (output/'audit.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    hico=Path('results/hico_iif')
    for src,dst in [('metrics.csv','per_sample_comparison.csv'),('config.json','run_config.json'),('hico_iif_significance.csv','significance.csv'),('hico_iif_bootstrap.json','bootstrap.json')]:
        shutil.copyfile(hico/src,hico/dst)
    s=json.loads((hico/'summary.json').read_text())
    with (hico/'summary.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream); writer.writerow(['metric','top1','ltpa','ltpa_minus_top1','samples','zero_ground_truths'])
        for metric in ('KLD','SIM','NSS'):
            a=s['methods']['spatial_top1'][metric]; b=s['methods']['adjacent2'][metric]
            writer.writerow([metric,a,b,b-a,s['counts']['valid'],s['counts']['zero_ground_truths']])
    print(json.dumps(reports,indent=2))


if __name__ == '__main__':
    main()
