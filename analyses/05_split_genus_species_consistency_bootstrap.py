
#!/usr/bin/env python3



import argparse
import json
import pickle
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon

REF_DB_PATH = '/data1/yebin/SnailDist_v1/data/reference_db_final_with_optimized_MULTIBARCODES.pkl'
CANDIDATE_CSV = '/data1/yebin/SnailDist_v1/analyses/adaptive_split_candidates_genus_P99.csv'
OUTPUT_DIR = '/data1/yebin/SnailDist_v1/analyses/split_consistency_revised'
SEED_LIST = [42, 123, 456, 789, 101112]
PREFIX = 'POSSI_Split_BOOTSTRAP_genus_nn_consistency'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference_db', default=REF_DB_PATH)
    p.add_argument('--candidate_csv', default=CANDIDATE_CSV, help='CSV with child_id column (all P99 candidates)')
    p.add_argument('--output_dir', default=OUTPUT_DIR)
    p.add_argument('--sample_metadata', help='CSV: row_index (0-based DB row), source_id (original specimen/record ID); optional is_original (0/1). Must cover every DB row. With is_original, only original rows are eligible; otherwise use one representative per source.')
    p.add_argument('--allow_unverified_sources', action='store_true', help='Explicitly allow row-level analysis if provenance is unavailable. Cannot exclude nonidentical augmentations of the same source. Not recommended for final inference.')
    p.add_argument('--seeds', type=int, nargs='+', default=SEED_LIST)
    p.add_argument('--n_bootstrap', type=int, default=1000, help='Resamples of fixed binary NN indicators; 0 disables descriptive bootstrap')
    p.add_argument('--bootstrap_seed', type=int, default=20261209)
    p.add_argument('--block_size', type=int, default=512, help='Rows per pairwise cosine distance block')
    p.add_argument('--tie_atol', type=float, default=1e-12, help='Absolute distance tolerance for nearest-neighbor ties; first DB row chosen')
    p.add_argument('--family_permutations', type=int, default=9999, help='Family-block sign-flip sensitivity test draws (0 disables)')
    p.add_argument('--no_plots', action='store_true')
    a = p.parse_args()
    if a.n_bootstrap < 0 or a.block_size < 1 or a.tie_atol < 0 or a.family_permutations < 0:
        p.error('Invalid bootstrap, block_size, tie_atol or permutation setting')
    if any(s < 0 for s in a.seeds + [a.bootstrap_seed]) or len(set(a.seeds)) != len(a.seeds):
        p.error('Seeds must be nonnegative and outer seeds unique')
    if not a.sample_metadata and not a.allow_unverified_sources:
        p.error('Source provenance is absent: provide --sample_metadata or explicitly use --allow_unverified_sources for a provisional row-level analysis.')
    if a.sample_metadata and a.allow_unverified_sources:
        p.error('Use --sample_metadata OR --allow_unverified_sources, not both')
    return a


def label_array(x, name):
    x = np.asarray(x).reshape(-1)
    v = pd.to_numeric(pd.Series(x), errors='coerce').to_numpy(dtype=float)
    valid = np.isfinite(v) & (v >= 0) & (v == np.floor(v)) & (v < 2**53)
    # Unknown/NA/-1 and other invalid labels are not biological species.
    out = np.full(len(v), -1, dtype=np.int64)
    out[valid] = v[valid].astype(np.int64)
    return out


def read_data(path):
    with open(path, 'rb') as f:
        db = pickle.load(f)
    tf = db['training_features']
    X = np.asarray(tf['genus']['features'])
    g, s, f = [label_array(tf[k]['labels'], k) for k in ('genus', 'species', 'family')]
    if X.ndim != 2 or X.shape[1] == 0 or not (len(X) == len(g) == len(s) == len(f)):
        raise ValueError('Genus features and genus/species/family labels must share DB row order and length')
    return X, g, s, f, db.get('class_names', {}).get('genus', {})


def read_candidates(path):
    df = pd.read_csv(path)
    ids = label_array(df['child_id'], 'child_id')
    if (ids < 0).any():
        raise ValueError('Candidate child_id contains missing or non-integer IDs')
    return sorted(set(map(int, ids)))


def representative_mask(path, X, g, s, f, eligible):
    """One source per original biological record, globally. Conflicting known
    genus/species/family IDs within a source are excluded rather than guessed.
    If original flags exist, never use augmentation-only groups.
    """
    n = len(g)
    if path:
        meta = pd.read_csv(path, dtype={'source_id': 'string'})
        if not {'row_index', 'source_id'} <= set(meta.columns):
            raise ValueError('Metadata requires row_index and source_id')
        idx = label_array(meta['row_index'], 'row_index')
        if len(idx) != n or not np.array_equal(np.sort(idx), np.arange(n)):
            raise ValueError('Metadata must contain every 0-based DB row_index exactly once')
        meta = meta.assign(row_index=idx).sort_values('row_index').reset_index(drop=True)
        source = meta['source_id'].str.strip()
        if source.isna().any() or source.isin(['', '-1', 'NA', 'None', 'nan']).any():
            raise ValueError('Every row requires a valid source_id; do not infer unknown sources')
        original = None
        if 'is_original' in meta:
            v = meta['is_original'].astype(str).str.strip().str.lower()
            if not v.isin(['1','0','true','false','1.0','0.0']).all():
                raise ValueError('is_original must be boolean or 0/1')
            original = v.isin(['1','true','1.0']).to_numpy()
        selected = np.zeros(n, dtype=bool)
        conflicts = no_original = no_eligible = 0
        for inds in meta.groupby(source, sort=False).indices.values():
            inds = np.asarray(inds, dtype=int)
            if any(len(np.unique(y[inds][y[inds] >= 0])) > 1 for y in (g,s,f)):
                conflicts += 1
                continue
            if original is not None:
                inds = inds[original[inds]]
                if not len(inds):
                    no_original += 1
                    continue
            inds = inds[eligible[inds]]
            if not len(inds):
                no_eligible += 1
                continue
            selected[inds[0]] = True
        return selected, {'provenance_mode': 'original_only_one_per_source' if original is not None else 'one_representative_per_source', 'n_sources': int(source.nunique()), 'conflicting_source_groups_excluded': conflicts, 'source_groups_without_original': no_original, 'source_groups_without_eligible_row': no_eligible}
    # Exact duplicate genus embeddings with identical known labels are collapsed
    # as a conservative fallback. Distinct sources with identical embeddings may
    # also be collapsed; different augmentations cannot be identified this way.
    warnings.warn('UNVERIFIED SOURCE PROVENANCE: exact same-label feature duplicates collapsed; other same-source records may remain. Results are provisional.', RuntimeWarning)
    selected = np.zeros(n, dtype=bool)
    seen = set()
    for i in np.flatnonzero(eligible):
        row = np.ascontiguousarray(X[i]).copy()
        row[row == 0] = 0  # normalize signed zero for exact-byte comparisons
        key = (int(g[i]), int(s[i]), row.tobytes())
        if key not in seen:
            selected[i] = True
            seen.add(key)
    return selected, {'provenance_mode': 'unverified_row_level_exact_duplicates_collapsed', 'n_sources': None}


def nearest_indicators(features, labels, block_size=512, tie_atol=1e-12):
    """Input: eligible unique-source records in DB row order. Exclude diagonal.
    Ties within absolute tolerance: choose first DB row; track tie diagnostics.
    Return one binary indicator per row. Never resample the feature matrix.
    """
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    n = len(y)
    if n < 2 or len(X) != n or (y < 0).any():
        raise ValueError('NN requires >=2 records and no missing species labels')
    if not np.isfinite(X).all() or (np.linalg.norm(X, axis=1) <= 0).any():
        raise ValueError('Nonfinite or zero feature vector in eligible records')
    nn = np.empty(n, dtype=np.int64)
    tied = cross_tie = 0
    for lo in range(0, n, block_size):
        hi = min(lo + block_size, n)
        D = cdist(X[lo:hi], X, metric='cosine')
        rows = np.arange(hi-lo)
        D[rows, np.arange(lo, hi)] = np.inf
        minima = D.min(axis=1)
        if not np.isfinite(minima).all():
            raise ValueError('No finite non-self neighbor')
        mask = D <= minima[:,None] + tie_atol
        near = mask.argmax(axis=1)
        nn[lo:hi] = near
        tied += int((mask.sum(axis=1)>1).sum())
        cross_tie += int((np.any(mask & (y[None,:] != y[near,None]), axis=1)).sum())
    return (y == y[nn]).astype(np.uint8), tied, cross_tie


def bootstrap_indicators(indicators, n_bootstrap, seed):
    """Equivalent to sampling binary indicators with replacement. Binomial
    avoids allocating n_bootstrap x n_samples. Descriptive fixed-graph SD only;
    not a CI for independent biological samples or a new reference database.
    """
    n = len(indicators)
    mean = float(np.mean(indicators))
    if not n_bootstrap:
        return mean, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.binomial(n, mean, size=n_bootstrap)/n
    return mean, float(draws.mean()), float(draws.std(ddof=1 if n_bootstrap>1 else 0))


def weighted_match(candidate_ids, pools, info, seed):
    """Random candidate order within each family; controls without replacement.
    All candidates in a family share its eligible control pool. If controls are
    scarce, random candidate ordering selects a subset. No reuse within seed.
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    for gid in candidate_ids:
        groups[info[gid]['family_id']].append(gid)
    matches, unmatched = [], []
    for fid in sorted(groups):
        cands = sorted(groups[fid]); rng.shuffle(cands)
        available = sorted(pools.get(fid, []))
        for gid in cands:
            if not available:
                unmatched.append(gid)
                continue
            n = info[gid]['n_samples']
            weights = [1/(abs(info[h]['n_samples']-n)/n + 0.01) for h in available]
            pos = rng.choices(range(len(available)), weights=weights, k=1)[0]
            chosen = available.pop(pos)
            matches.append((gid,chosen,weights[pos]/sum(weights)))
    return sorted(matches), sorted(unmatched)


def family_signflip(diffs, families, n_draws, seed):
    """Exploratory one-sided family-block sign-flip sensitivity analysis.
    Equal weight per family; assumes symmetric family-level differences.
    """
    if not n_draws:
        return np.nan
    arr = pd.DataFrame({'family':families,'d':diffs}).groupby('family')['d'].mean().to_numpy()
    m = len(arr)
    if m < 2:
        return np.nan
    obs = arr.sum()
    if m <= 15:
        codes = np.arange(2**m, dtype=np.uint32)[:,None]
        signs = 2*((codes >> np.arange(m,dtype=np.uint32)) & 1).astype(np.int8)-1
        return float(np.mean(signs @ arr <= obs + 1e-12))
    rng = np.random.default_rng(seed)
    count = 0
    for lo in range(0,n_draws,512):
        size=min(512,n_draws-lo)
        signs=rng.integers(0,2,size=(size,m),dtype=np.int8)*2-1
        count += int(np.sum(signs @ arr <= obs+1e-12))
    return (count+1)/(n_draws+1)


def plot_results(combined, seeds, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if combined.empty:
        return
    # Pooled per-seed matches are descriptive, not independent observations.
    fig, ax = plt.subplots(figsize=(5,5))
    ax.boxplot([combined.consistency_cand_mean,combined.consistency_ctrl_mean], labels=['Candidate','Control'])
    ax.set_ylabel('NN species consistency'); ax.set_ylim(-.03,1.03)
    ax.set_title('All seed-specific pairs (descriptive)')
    fig.tight_layout(); fig.savefig(out/f'{PREFIX}_boxplot.png',dpi=300); plt.close(fig)
    cols=min(3,len(seeds)); rows=(len(seeds)+cols-1)//cols
    fig, axes = plt.subplots(rows,cols,figsize=(4*cols,4*rows),squeeze=False)
    for ax, seed in zip(axes.flat,seeds):
        d=combined[combined.seed==seed]
        ax.scatter(d.consistency_ctrl_mean,d.consistency_cand_mean,alpha=.65,s=16)
        ax.plot([0,1],[0,1],'k--',lw=1); ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),title=f'Seed {seed} (n={len(d)})',xlabel='Control consistency',ylabel='Candidate consistency')
    for ax in list(axes.flat)[len(seeds):]: ax.set_visible(False)
    fig.tight_layout(); fig.savefig(out/f'{PREFIX}_multiseed_facet.png',dpi=300); plt.close(fig)


def main():
    a=parse_args()
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    X,g,s,f,names=read_data(a.reference_db)
    cands=read_candidates(a.candidate_csv); candset=set(cands)
    finite=np.isfinite(X).all(axis=1)
    nonzero=np.any(X!=0,axis=1)
    eligible=(g>=0)&(s>=0)&finite&nonzero
    selected, provenance=representative_mask(a.sample_metadata,X,g,s,f,eligible)
    # Preserve original majority family mapping across known genus/family labels,
    # but report conflicts; exclude ties instead of arbitrarily choosing a family.
    family_counts=defaultdict(Counter)
    raw_indices=defaultdict(list); by_genus=defaultdict(list)
    for i in np.flatnonzero(g>=0):
        gid=int(g[i]); raw_indices[gid].append(i)
        if f[i]>=0: family_counts[gid][int(f[i])]+=1
        if selected[i]: by_genus[gid].append(i)
    # Determine genus eligibility using the SAME records used for NN and weights.
    info={}; audit=[]; pools=defaultdict(list)
    for gid in sorted(set(raw_indices)|candset):
        raw=np.asarray(raw_indices.get(gid,[]),dtype=int)
        inds=np.asarray(by_genus.get(gid,[]),dtype=int)
        counts=family_counts[gid].most_common()
        fid=counts[0][0] if counts and (len(counts)==1 or counts[0][1]>counts[1][1]) else None
        nsp=len(np.unique(s[inds])); reason='eligible'
        if fid is None: reason='no_unique_family_mapping'
        elif len(inds)<2: reason='fewer_than_two_eligible_records'
        elif nsp<2: reason='fewer_than_two_labeled_species'
        entry={'genus_id':gid,'genus_name':names.get(gid,names.get(str(gid),'Unknown')),'family_id':fid,'is_candidate':gid in candset,'n_raw_records':len(raw),'n_missing_species':int((s[raw]<0).sum()),'n_invalid_features':int((~(finite[raw]&nonzero[raw])).sum()),'n_eligible_before_source_filter':int(eligible[raw].sum()),'n_samples':len(inds),'n_species':nsp,'n_family_labels':len(counts),'n_singleton_species':int(sum(v==1 for v in Counter(s[inds]).values())),'eligibility':reason}
        audit.append(entry)
        if reason!='eligible': continue
        info[gid]={**entry,'indices':inds}
        if gid not in candset: pools[fid].append(gid)
    pd.DataFrame(audit).to_csv(out/'genus_eligibility.csv',index=False)
    valid_cands=[gid for gid in cands if gid in info and pools.get(info[gid]['family_id'])]
    # Only compute NN for genera that can participate in a match; cache once.
    relevant=set(valid_cands)
    for gid in valid_cands: relevant.update(pools[info[gid]['family_id']])
    stats={}
    for gid in sorted(relevant):
        inds=info[gid]['indices']
        binary,ties,cross=nearest_indicators(X[inds],s[inds],a.block_size,a.tie_atol)
        point,bmean,sd=bootstrap_indicators(binary,a.n_bootstrap,np.random.SeedSequence([a.bootstrap_seed,gid]))
        stats[gid]={'consistency':point,'bootstrap_mean':bmean,'bootstrap_sd':sd,'n_nn_ties':ties,'n_cross_species_nn_ties':cross}
    stat_cols=['genus_id','genus_name','family_id','is_candidate','n_samples','n_species','consistency','bootstrap_mean','bootstrap_sd','n_nn_ties','n_cross_species_nn_ties']
    pd.DataFrame([{k:v for k,v in {**info[gid],**v}.items() if k in stat_cols} for gid,v in stats.items()],columns=stat_cols).to_csv(out/'genus_consistency.csv',index=False)
    allpairs=[]; summaries=[]; unmatched_rows=[]
    pair_cols=['seed','genus_id','genus_name','family_id','n_samples_cand','n_species_cand','consistency_cand_mean','consistency_cand_std','control_id','control_name','control_n_samples','control_n_species','consistency_ctrl_mean','consistency_ctrl_std','bootstrap_cand_mean','bootstrap_ctrl_mean','difference','relative_sample_size_difference','control_selection_probability','cand_nn_ties','ctrl_nn_ties','cand_cross_species_nn_ties','ctrl_cross_species_nn_ties']
    for seed in a.seeds:
        matches,unmatched=weighted_match(valid_cands,pools,info,seed)
        for gid in cands:
            if gid not in valid_cands or gid in unmatched:
                reason=next((e['eligibility'] for e in audit if e['genus_id']==gid),'missing') if gid not in info else ('no_eligible_control' if gid not in valid_cands else 'controls_exhausted_within_seed')
                unmatched_rows.append({'seed':seed,'genus_id':gid,'reason':reason})
        rows=[]
        for gid,h,prob in matches:
            i,j=info[gid],info[h]; u,v=stats[gid],stats[h]
            rows.append(dict(seed=seed,genus_id=gid,genus_name=i['genus_name'],family_id=i['family_id'],n_samples_cand=i['n_samples'],n_species_cand=i['n_species'],consistency_cand_mean=u['consistency'],consistency_cand_std=u['bootstrap_sd'],control_id=h,control_name=j['genus_name'],control_n_samples=j['n_samples'],control_n_species=j['n_species'],consistency_ctrl_mean=v['consistency'],consistency_ctrl_std=v['bootstrap_sd'],bootstrap_cand_mean=u['bootstrap_mean'],bootstrap_ctrl_mean=v['bootstrap_mean'],difference=u['consistency']-v['consistency'],relative_sample_size_difference=abs(j['n_samples']-i['n_samples'])/i['n_samples'],control_selection_probability=prob,cand_nn_ties=u['n_nn_ties'],ctrl_nn_ties=v['n_nn_ties'],cand_cross_species_nn_ties=u['n_cross_species_nn_ties'],ctrl_cross_species_nn_ties=v['n_cross_species_nn_ties']))
        df=pd.DataFrame(rows,columns=pair_cols)
        df.to_csv(out/f'{PREFIX}_seed_{seed}.csv',index=False); allpairs.append(df)
        d=df.difference.to_numpy(dtype=float); n=len(d)
        w=p=np.nan; status='insufficient_pairs'
        if n>=2:
            if np.all(d==0): w,p,status=0.,1.,'all_tied'
            else:
                test=wilcoxon(d,alternative='less',zero_method='wilcox'); w,p,status=float(test.statistic),float(test.pvalue),'ok'
        mc=float(df.consistency_cand_mean.median()) if n else np.nan
        mt=float(df.consistency_ctrl_mean.median()) if n else np.nan
        fp=family_signflip(d,df.family_id,a.family_permutations,seed) if n else np.nan
        summaries.append(dict(seed=seed,n_pairs=n,n_families=df.family_id.nunique(),n_unmatched_candidates=len(cands)-n,w_stat=w,p_value=p,test_status=status,median_cand=mc,median_ctrl=mt,diff=mc-mt,median_paired_difference=float(np.median(d)) if n else np.nan,mean_paired_difference=float(np.mean(d)) if n else np.nan,n_cand_lower=int((d<0).sum()),n_equal=int((d==0).sum()),n_cand_higher=int((d>0).sum()),significant=bool(p<.05) if np.isfinite(p) else None,family_signflip_p=fp))
        print(f'Seed {seed}: pairs={n}, Wilcoxon p={p:.6g}, family-block sensitivity p={fp:.6g}',flush=True)
    combined=pd.concat(allpairs,ignore_index=True)
    summary=pd.DataFrame(summaries)
    combined.to_csv(out/f'{PREFIX}_all_seeds.csv',index=False)
    summary.to_csv(out/f'{PREFIX}_summary.csv',index=False)
    pd.DataFrame(unmatched_rows,columns=['seed','genus_id','reason']).to_csv(out/'unmatched_candidates.csv',index=False)
    config={**vars(a),**provenance,'n_raw_rows':len(g),'n_missing_species_rows':int((s<0).sum()),'n_eligible_before_source_filter':int(eligible.sum()),'n_selected_rows':int(selected.sum()),'n_candidates':len(cands),'n_candidates_with_eligible_controls':len(valid_cands),'n_testable_seeds':int(summary.p_value.notna().sum()),'n_significant_seeds':int((summary.p_value<.05).sum()),'point_estimate':'full fixed eligible reference set; legacy consistency_*_mean columns hold exact means; bootstrap means/SD separate','matching':'without replacement within each seed; random candidate order within family; weights inverse relative size difference plus 0.01','ties':'first eligible DB row among ties within tie_atol','inference':'Wilcoxon group-level, seeds not independent; family sign-flip exploratory sensitivity; bootstrap SD descriptive only'}
    (out/'analysis_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    if not a.no_plots: plot_results(combined,a.seeds,out)
    print(summary.to_string(index=False)); print(f'Output: {out}')
    if not a.sample_metadata: print('WARNING: provisional row-level results; source independence not verified.')


if __name__=='__main__':
    main()
