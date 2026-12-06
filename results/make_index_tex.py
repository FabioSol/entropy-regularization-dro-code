"""Write the Appendix D summary table and results/INDEX.md from results/index.json (made by run_index.py).

Table output: results/appD_index.tex, or the path in the LRD_INDEX_TEX environment variable.

Descriptions are in the thesis's v3 terms; the code's check titles use older vocabulary.
Run from the repository root:  python results/make_index_tex.py
"""
import json
import os

DESC = {
 'C1.1': 'Worked example: label smoothing, DRO estimator, worst cases',
 'C1.2': 'Additional excess risk at the coverage radius (39\\%, 55\\%, 72\\%)',
 'C3.1': 'Centers and regularizer values on the running example',
 'C3.2': 'Closed form of $\\Dr$ against numerical minimization',
 'C3.3': 'Subgradient identities, including at ties',
 'C3.4': 'Uniqueness of the DRO estimator',
 'C3.5': 'Saturation, and distance to $\\phat$ equal to $\\eps$',
 'C3.6': 'DRO estimator on the running example, and its ties',
 'C3.7': 'Order preservation in smooth balls, ties at the endpoints',
 'C3.8': 'Maximum-entropy and minimax identity',
 'C3.9': 'Directions of members and relatives off the one-hot line',
 'C3.10': 'Parameter maps of the related estimators',
 'C4.1': 'DRO estimator against add-one-half, 18 settings',
 'C4.2': 'The same comparison, 45 settings',
 'C4.3': 'Constants $c_q(p)$, computed two ways',
 'C4.4': 'Constants from the risk derivatives at $\\eps = 0$',
 'C4.5': '$N\\epsstar(N)$ converges to $c_q(p)$',
 'C4.6': 'Data of the convergence figure',
 'C4.7': 'Coverage at the risk-optimal and coverage radii',
 'C4.8': 'Crossover sample size $N_\\times$',
 'C4.9': 'Local regime near the uniform distribution',
 'C5.1': 'Family against oracle uniform shrinkage, 18 settings',
 'C5.2': 'Plug-in radius $c_q(\\hat p)/N$ against add-one-half',
 'C5.3': 'Removable excess risk, family against shrinkage',
 'C5.4': 'Every CIFAR-10H number in the text',
 'C5.5': 'CIFAR-10H sensitivity: extended grid and smoothed truths',
 'C5.6': 'Oracle comparison on a finer grid, recomputed',
 'C5.7': 'Held-out CIFAR-10H votes favor the confusion tail',
 'C5.8': 'CIFAR-10H under the tail estimated from held-out votes',
 'C5.9': 'CIFAR-10H with a radius chosen from held-out votes',
 'C6.1': 'Symmetric noise gives $\\phat$ on the line to $u$',
 'C6.2': 'Closed-form solution path under symmetric noise',
 'C6.3': 'The worst case lies toward more noise',
 'C6.4': 'Exact collapse threshold of the training objective',
 'C6.5': 'Label-noise sweep: accuracy of every arm',
 'C6.6': 'Calibration under two selection rules',
 'C6.7': 'Chosen strength, collapse threshold, covering radius',
 'C6.10': 'The stored sweep reproduces from the code',
 'C7.1': 'The bound is never below the exact worst case',
 'C7.2': 'Tightness criterion without ties',
 'C7.3': 'Distance of logits to the nearest tie',
 'C7.4': 'Tightness for the Euclidean ball',
 'C7.5': 'The guarantee on the running example',
 'C7.6': 'One-hot tightness equals correct classification',
 'C7.7': 'Tightness under ties: face against vertex',
 'CA.1': 'Hessian bounded at a single center entry',
 'CA.2': 'Uniform second-order remainder',
 'CA.3': 'Fitted slopes of the two radii',
 'CB.1': 'Center equation',
 'CB.3': 'Nonconvexity in $x$, convexity in logits',
 'CB.4': 'Barrier bound',
 'CB.5': '$\\ell_1$ path equals the closed form of Ho and Yeung',
 'CB.6': 'Box path equals the clipping closed form',
 'CB.9': 'Endpoint members coincide for three classes',
 'CB.11': 'General sum-zero ambiguity sets',
 'CB.12': 'Margin-based label smoothing on one-hot labels',
 'CC.1': 'Certified worst case for the Euclidean ball',
}

PARTS = [('C1', 'Chapter 1'), ('C3', 'Chapter 3'), ('C4', 'Chapter 4'), ('C5', 'Chapter 5'),
         ('C6', 'Chapter 6'), ('C7', 'Chapter 7'), ('CA', 'Appendix A'), ('CB', 'Appendix B'),
         ('CC', 'Appendix C')]


def minutes(sec):
    return f'{sec / 60:.0f} min' if sec >= 60 else '< 1 min'


if __name__ == '__main__':
    rows = json.load(open('results/index.json'))
    assert set(DESC) == {r['thesis_id'] for r in rows}, 'description list out of sync with ids.py'
    # Table D.1: one row per chapter (the per-check index is results/INDEX.md)
    out = [r'\begin{table}[h]', r'  \centering\footnotesize', r'  \begin{tabular}{@{}lcccl@{}}', r'    \toprule',
           r'    part & checks & pass & run time & identifiers \\', r'    \midrule']
    for pre, name in PARTS:
        rs = [r for r in rows if r['thesis_id'].split('.')[0] == pre]
        ids = f"{rs[0]['thesis_id']}--{rs[-1]['thesis_id']}" if len(rs) > 1 else rs[0]['thesis_id']
        out.append(f"    {name} & ${len(rs)}$ & ${sum(r['passed'] for r in rs)}$ & "
                   f"{minutes(sum(r['seconds'] for r in rs))} & {ids} \\\\")
    out += [r'    \midrule',
            f"    total & ${len(rows)}$ & ${sum(r['passed'] for r in rows)}$ & "
            f"{sum(r['seconds'] for r in rows) / 3600:.1f} h & \\\\",
            r'    \bottomrule', r'  \end{tabular}',
            r'  \caption[Verification index, by chapter.]{Verification index, by chapter: the number of checks,',
            r'    the number that pass in the last run of all checks, and their run time on a laptop. The',
            r'    index with one row per check is \texttt{results/INDEX.md} of the code repository. Identifiers',
            r'    skip the numbers of checks whose material is no longer in the thesis.',
            r'    \protect\label{tab:index}}', r'\end{table}']
    open(os.environ.get('LRD_INDEX_TEX', 'results/appD_index.tex'), 'w').write('\n'.join(out) + '\n')
    # results/INDEX.md: one row per check
    md = ['# Verification index', '', 'One row per check cited by the thesis (Appendix D). Generated by',
          '`results/make_index_tex.py` from `results/index.json`.', '',
          '| check | registry | what is verified | thesis label | result | seconds |', '|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['thesis_id']} | {r['registry_id']} | {DESC[r['thesis_id']]} | `{r['label']}` | "
                  f"{'pass' if r['passed'] else 'FAIL'} | {r['seconds']:.0f} |")
    open('results/INDEX.md', 'w').write('\n'.join(md) + '\n')
    print(f"{len(rows)} checks, {sum(r['passed'] for r in rows)} pass")
