import numpy as np, scipy.sparse.linalg as spla
from heat import *
from qsim import chain, phys
for n in [2,3,4,5,6]:
    p=HeatProblem(n,n); A=setA(p).tocsc(); _,_,bh=set_b(p)
    x=spla.spsolve(A,bh); psi=x/np.linalg.norm(x)
    row=[]
    for order in ["blocked","interleaved"]:
        o=[phys(l,n,n) for l in chain(n,n,order)]
        sv=schmidt_values(p,psi,o)
        r3=max((s>1e-3).sum() for s in sv); r6=max((s>1e-6).sum() for s in sv)
        # truncation error of best rank-2 at worst bond
        t2=max(np.sqrt((s[2:]**2).sum()) for s in sv)
        row.append(f"{order}: maxrank(1e-3)={r3} maxrank(1e-6)={r6} rank2-trunc={t2:.1e}")
    # x|y cut
    s=np.linalg.svd(psi.reshape(2**n,2**n),compute_uv=False)
    print(f"n={2*n}q |", " | ".join(row), f"| x|y Schmidt: {np.round(s[:4],4)}")
