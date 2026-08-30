"""Audit exact image/GT overlap; diagnostic only, never changes formal samples."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokag.paired_statistics import analyze_paired_rows


def read_rows(path):
    with Path(path).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_hash(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('L'))
    return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()


def cluster_ci(rows, image_hashes):
    groups={}
    for r in rows:
        groups.setdefault(image_hashes[r['sample_id']],[]).append(r)
    sums=[]; counts=[]
    for group in groups.values():
        counts.append(len(group))
        sums.append([sum(float(r['adjacent2_'+m])-float(r['spatial_top1_'+m]) for r in group) for m in ('KLD','SIM','NSS')])
    sums=np.array(sums); counts=np.array(counts)
    rng=np.random.default_rng(42); values=[]
    for _ in range(100):
        idx=rng.integers(len(groups),size=(500,len(groups)))
        values.append(sums[idx].sum(axis=1)/counts[idx].sum(axis=1)[:,None])
    means=np.concatenate(values)
    return {'num_image_clusters':len(groups),'iterations':50000,'seed':42,'weighting':'resample exact-image clusters; pooled sample-weighted mean within each bootstrap draw','metrics':{m:{'ci_low':float(np.percentile(means[:,j],2.5)),'ci_high':float(np.percentile(means[:,j],97.5))} for j,m in enumerate(('KLD','SIM','NSS'))}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agd-test-root',type=Path,required=True)
    parser.add_argument('--hico-test-root',type=Path,required=True)
    args=parser.parse_args()
    agd=read_rows('results/main/metrics.csv'); hico=read_rows('results/hico_iif/metrics.csv')
    agd_ids={r['sample_id'] for r in agd}; hico_ids={r['sample_id'] for r in hico}
    roots=[args.agd_test_root,args.hico_test_root]
    hashes=[{r['sample_id']:file_hash(root/'egocentric'/r['sample_id']) for r in rows} for root,rows in zip(roots,[agd,hico])]
    # A common ID alone is not proof that the underlying images are identical.
    assert all(hashes[0][sid] == hashes[1][sid] for sid in agd_ids & hico_ids), "Common IDs have different images"
    gt_hashes=[{r['sample_id']:file_hash(root/'GT'/Path(r['sample_id']).with_suffix('.png')) for r in rows} for root,rows in zip(roots,[agd,hico])]
    seen=set(hashes[0].values()); overlap=[]; new=[]; manifest=[]
    for r in hico:
        sid=r['sample_id']; known=hashes[1][sid] in seen
        (overlap if known else new).append(r)
        manifest.append({'sample_id':sid,'image_sha256':hashes[1][sid],'gt_sha256':gt_hashes[1][sid],'image_hash_seen_in_agd':known,'same_id_in_agd':sid in agd_ids,'same_gt_file_in_agd':gt_hashes[1][sid]==gt_hashes[0].get(sid),'same_gt_pixels_in_agd':pixel_hash(roots[0]/'GT'/Path(sid).with_suffix('.png'))==pixel_hash(roots[1]/'GT'/Path(sid).with_suffix('.png')) if sid in agd_ids else False})
    output=Path('results/evidence_audit'); output.mkdir(parents=True,exist_ok=True)
    with (output/'dataset_overlap.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[0])); writer.writeheader(); writer.writerows(manifest)
    rescue=read_rows('results/hico_iif_token_rescue/token_rescue.csv')
    new_ids={r['sample_id'] for r in new}
    new_misses=[r for r in rescue if r['sample_id'] in new_ids]
    new_rescues=[r for r in new_misses if r['successful_rescue']=='True']
    result={
        'formal_sets_unchanged':True,'diagnostic_only':True,
        'common_sample_ids':len(agd_ids&hico_ids),
        'same_image_and_gt_files':sum(r['same_id_in_agd'] and r['image_hash_seen_in_agd'] and r['same_gt_file_in_agd'] for r in manifest),
        'same_image_and_gt_pixels':sum(r['same_id_in_agd'] and r['image_hash_seen_in_agd'] and r['same_gt_pixels_in_agd'] for r in manifest),
        'gt_file_differences':[r['sample_id'] for r in manifest if r['same_id_in_agd'] and not r['same_gt_file_in_agd']],
        'agd_unique_image_hashes':len(seen),'hico_unique_image_hashes':len(set(hashes[1].values())),
        'hico_overlapping_image_samples':len(overlap),'hico_new_image_samples':len(new),
        'hico_new_unique_images':len({hashes[1][r['sample_id']] for r in new}),
        'new_image_sample_statistics':analyze_paired_rows(new),
        'new_image_rescue':{'index_misses':len(new_misses),'rescues':len(new_rescues),'rate':len(new_rescues)/len(new_misses)},
        'cluster_bootstrap':{'agd_all':cluster_ci(agd,hashes[0]),'hico_all':cluster_ci(hico,hashes[1]),'hico_new':cluster_ci(new,hashes[1])},
    }
    (output/'dataset_overlap.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
