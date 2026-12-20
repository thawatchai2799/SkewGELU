"""make_figures.py -- Figures 1-3 of the SkewGELU manuscript (data-free).  usage: python make_figures.py [outdir]"""
import os, sys
import numpy as np, matplotlib
MINUS = "\u2212"   # unicode minus for legend labels
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize
from scipy.special import owens_t as T
phi=stats.norm.pdf; Phi=stats.norm.cdf
F=lambda x,a: Phi(x)-2*T(x,a); f=lambda x,a: x*F(x,a); fp=lambda x,a: F(x,a)+2*x*phi(x)*Phi(a*x)
plt.rcParams.update({"font.family":"serif","font.size":9,"savefig.dpi":600,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
GREY="#777777"; cols={-2:"#1D9E75",-1:"#2E7D32",0:"#534AB7",1:"#BA7517",2:"#C0392B"}
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)
def save(fig,n):
    fig.savefig(os.path.join(OUT, n + ".png"),bbox_inches="tight"); fig.savefig(os.path.join(OUT, n + ".pdf"),bbox_inches="tight"); plt.close(fig)
x=np.linspace(-4,3,1401)
fig,ax=plt.subplots(1,2,figsize=(7.2,2.5))
for a in (-2,-1,0,1,2):
    lab={-2:"$\\alpha$ = \u22122",-1:"$\\alpha$ = \u22121 (gate $2\\Phi-\\Phi^2$)",0:r"$\alpha$ = 0 (GELU)",1:r"$\alpha$ = 1 (gate $\Phi^2$)",2:r"$\alpha$ = 2"}[a]
    ax[0].plot(x,f(x,a),color=cols[a],lw=1.1,label=lab); ax[1].plot(x,fp(x,a),color=cols[a],lw=1.1)
ax[0].plot(x,np.maximum(x,0),color=GREY,lw=0.8,ls="--",label="ReLU")
ax[0].set_title(r"(a) SkewGELU$_\alpha$(x)",fontsize=9); ax[1].set_title("(b) first derivative",fontsize=9)
ax[0].set_ylim(-0.5,3); ax[1].set_ylim(-0.35,1.35)
for a_ in ax: a_.set_xlabel("x"); a_.axhline(0,color=GREY,lw=0.4); a_.axvline(0,color=GREY,lw=0.4)
ax[0].legend(fontsize=6.5,frameon=False,loc="upper left"); fig.tight_layout(w_pad=1.2); save(fig,"fig1_units")
fig,ax=plt.subplots(1,2,figsize=(7.2,2.5))
for a in (-1,0,1):
    odd=0.5*(f(x,a)-f(-x,a)); even=0.5*(f(x,a)+f(-x,a))
    ax[0].plot(x,odd-0.5*x,color=cols[a],lw=1.1,label=r"$\alpha$ = %s"%str(a).replace("-",MINUS)); ax[1].plot(x,even,color=cols[a],lw=1.1,label=r"$\alpha$ = %s"%str(a).replace("-",MINUS))
ax[0].set_title(r"(a) odd part minus $\frac{1}{2}x$  (= $-2xT(x,\alpha)$)",fontsize=9); ax[1].set_title("(b) even part",fontsize=9)
for a_ in ax: a_.set_xlabel("x"); a_.axhline(0,color=GREY,lw=0.4); a_.axvline(0,color=GREY,lw=0.4)
ax[0].legend(fontsize=7,frameon=False); ax[1].legend(fontsize=7,frameon=False); fig.tight_layout(w_pad=1.2); save(fig,"fig2_odd_even")
al=np.linspace(-4,4,161); fp0=0.5-np.arctan(al)/np.pi; d=[]; xs=[]
for a in al:
    xstar=optimize.brentq(lambda x: fp(x,a), -8.0, -1e-9, xtol=1e-12); d.append(-f(xstar,a)); xs.append(xstar)   # unique root of f' on x < 0 (Theorem 6)
def E(g,a): return integrate.quad(lambda z: g(z,a)*phi(z),-12,12,limit=200)[0]
al2=np.linspace(-4,4,33); g1=[E(lambda z,a: fp(z,a)**2,a) for a in al2]; v1=[E(lambda z,a: f(z,a)**2,a) for a in al2]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.5))
ax[0].plot(al,fp0,color="#534AB7",lw=1.1,label=r"$f'(0) = \frac{1}{2} - \arctan(\alpha)/\pi$"); ax[0].plot(al,d,color="#BA7517",lw=1.1,label=r"depth $d(\alpha)$"); ax[0].plot(al,-np.array(xs),color="#1D9E75",lw=1.1,label=r"$|x^*(\alpha)|$")
ax[0].set_xlabel(r"$\alpha$"); ax[0].set_title("(a) origin slope, lobe depth and minimiser",fontsize=9); ax[0].legend(fontsize=6.5,frameon=False)
ax[1].plot(al2,g1,color="#534AB7",lw=1.1,marker="o",ms=2.5,label=r"$g_\alpha(1) = E[f'(z)^2]$"); ax[1].plot(al2,v1,color="#BA7517",lw=1.1,marker="s",ms=2.5,label=r"$v_\alpha(1) = E[f(z)^2]$")
ax[1].axhline(0.5,color=GREY,lw=0.5,ls=":"); ax[1].text(2.2,0.51,r"ReLU value $\frac{1}{2}$",fontsize=6.5,color=GREY)
ax[1].set_xlabel(r"$\alpha$"); ax[1].set_title("(b) Gaussian second moments at q = 1",fontsize=9); ax[1].legend(fontsize=6.5,frameon=False)
for a_ in ax: a_.axvline(0,color=GREY,lw=0.4)
fig.tight_layout(w_pad=1.2); save(fig,"fig3_constants"); print("done")
