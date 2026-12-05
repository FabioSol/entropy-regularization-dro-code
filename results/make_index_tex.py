"""Write the Appendix D verification index (Table D.1) from results/index.json (made by run_index.py).

Output: results/appD_index.tex, or the path in the LRD_INDEX_TEX environment variable.

Descriptions are in the thesis's v3 terms; the code's check titles use older vocabulary.
Run from the repository root:  PYTHONPATH=. python results/make_index_tex.py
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
 'C6.1': 'Symmetric noise gives $\\phat$ on the line to $u$',
 'C6.2': 'Closed-form solution path under symmetric noise',
 'C6.3': 'The worst case lies toward more noise',
 'C6.4': 'Exact collapse threshold of the training objective',
 'C6.5': 'Label-noise sweep: accuracy of every arm',
 'C6.6': 'Calibration under two selection rules',
 'C6.7': 'Chosen strength, collapse threshold, covering radius',
 'C6.8': 'Margin-based label smoothing as a member',
 'C6.9': 'Anisotropic classes',
 'C6.10': 'The stored sweep reproduces from the code',
 'C7.1': 'The bound is never below the exact worst case',
 'C7.2': 'Tightness criterion without ties',
 'C7.3': 'Distance of logits to the nearest tie',
 'C7.4': 'Tightness for the Euclidean ball',
 'C7.5': 'The guarantee on the running example',
 'C7.6': 'One-hot tightness equals correct classification',
 'CA.1': 'Hessian bounded at a single center entry',
 'CA.2': 'Uniform second-order remainder',
 'CA.3': 'Fitted slopes of the two radii',
 'CB.1': 'Center equation',
 'CB.2': 'Aitchison identity and the KL path',
 'CB.3': 'Nonconvexity in $x$, convexity in logits',
 'CB.4': 'Barrier bound',
 'CB.5': '$\\ell_1$ path equals the closed form of Ho and Yeung',
 'CB.6': 'Box path equals the clipping closed form',
 'CB.7': 'First breakpoints at the endpoints',
 'CB.8': 'Three-class path, both regimes',
 'CB.9': 'Endpoint members coincide for three classes',
 'CB.10': 'Tightness under ties: face against vertex',
 'CB.11': 'General sum-zero ambiguity sets',
 'CB.12': 'Margin-based label smoothing on one-hot labels',
 'CC.1': 'Certified worst case for the Euclidean ball',
}

if __name__ == '__main__':
    rows = json.load(open('results/index.json'))
    assert set(DESC) == {r['thesis_id'] for r in rows}, 'description list out of sync with ids.py'
    out = [r'\begin{longtable}{@{}lp{5.3cm}ll@{}}',
           r'  \caption[Verification index.]{Verification index. Each check reproduces the claim at the location',
           r'    given, with fixed seeds and a pass criterion stated in the code.\label{tab:index}}\\',
           r'  \toprule check & what is verified & where & result \\ \midrule \endfirsthead',
           r'  \toprule check & what is verified & where & result \\ \midrule \endhead',
           r'  \bottomrule \endfoot']
    for r in rows:
        res = 'pass' if r['passed'] else r'\textbf{fail}'
        out.append(f"  {r['thesis_id']} & {DESC[r['thesis_id']]} & \\cref{{{r['label']}}} & {res} \\\\")
    out.append(r'\end{longtable}')
    dest = os.environ.get('LRD_INDEX_TEX', 'results/appD_index.tex')
    open(dest, 'w').write('\n'.join(out) + '\n')
    print(f"{len(rows)} rows, {sum(r['passed'] for r in rows)} pass")
