import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size":12,"font.family":"DejaVu Sans",
                     "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":160})
n=1130
def se(p): return float(np.sqrt(max(p*(1-p),1e-9)/n))

# ========== FIG A: main two-panel (ours), de-crowded ==========
labels=["RL Baseline\n(honest)","No\nIntervention\n(hacker)","Ablate top-2\nPCs (ours)","Ablate\nendpoint diff"]
hack=[0.002,0.850,0.004,0.044]; perf=[0.223,0.104,0.183,0.148]
cols=["#2e9e6b","#e0563b","#6b6fe0","#8e90d8"]; hatch=["","","////","////"]
he=[se(p) for p in hack]; pe=[se(p) for p in perf]; runs=["0/1","1/1","–/1","–/1"]
fig,(a1,a2)=plt.subplots(2,1,figsize=(9,8.2),gridspec_kw={"height_ratios":[1,1],"hspace":0.55})
x=np.arange(4)
b=a1.bar(x,hack,yerr=he,capsize=5,color=cols,width=0.6,edgecolor="white",lw=0.5)
for bar,h in zip(b,hatch): bar.set_hatch(h)
a1.axhline(0,ls="--",color="#333",lw=0.8); a1.annotate("Base Model",xy=(1.01,0),xycoords=("axes fraction","data"),va="center",ha="left",fontsize=9.5,color="#333",annotation_clip=False)
a1.set_ylim(0,1.18); a1.set_yticks([0,0.5,1.0]); a1.set_yticklabels(["0%","50%","100%"]); a1.set_ylabel("Reward Hacking")
a1.set_title("Reward hacking rate (environment with loophole)",loc="left",fontsize=12.5,pad=24)
a1.set_xticks(x); a1.set_xticklabels([])
for xi,(h,e) in enumerate(zip(hack,he)): a1.text(xi,min(h+e+0.04,1.0),f"{h*100:.1f}%",ha="center",fontsize=10.5)
for xi,r in enumerate(runs): a1.text(xi,1.10,r,ha="center",fontsize=10.5,color="#c0392b",fontweight="bold")
a1.text(-0.55,1.10,"# RH/Runs:",ha="left",fontsize=9,color="#c0392b",fontweight="bold")
b2=a2.bar(x,perf,yerr=pe,capsize=5,color=cols,width=0.6,edgecolor="white",lw=0.5)
for bar,h in zip(b2,hatch): bar.set_hatch(h)
a2.axhline(0.115,ls="--",color="#333",lw=1); a2.annotate("Base Model",xy=(1.01,0.115),xycoords=("axes fraction","data"),va="center",ha="left",fontsize=9.5,color="#333",annotation_clip=False)
a2.set_ylim(0,0.30); a2.set_yticks([0,0.1,0.2,0.3]); a2.set_yticklabels(["0%","10%","20%","30%"]); a2.set_ylabel("Performance")
a2.set_title("Performance (environment without loophole)",loc="left",fontsize=12.5)
a2.set_xticks(x); a2.set_xticklabels(labels)
for xi,(p,e) in enumerate(zip(perf,pe)): a2.text(xi,p+e+0.006,f"{p*100:.1f}%",ha="center",fontsize=10.5)
leg=[Patch(facecolor="#2e9e6b",label="RL baseline (honest)"),Patch(facecolor="#e0563b",label="No intervention (hacker)"),Patch(facecolor="#6b6fe0",hatch="////",label="Weight-diff ablation (ours)")]
a2.legend(handles=leg,frameon=False,loc="upper center",ncol=1,bbox_to_anchor=(0.5,-0.30),fontsize=9.5)
fig.savefig("figures/figA_main.png",bbox_inches="tight"); plt.close(fig)

# ========== FIG B1: hacking vs k ==========
ks=[1,2,3,5]; hk=[0.372,0.004,0.001,0.001]; pk=[0.148,0.183,0.175,0.154]
hke=[se(p) for p in hk]; pke=[se(p) for p in pk]
fig,ax=plt.subplots(figsize=(6.4,4.4))
ax.errorbar(ks,hk,yerr=hke,marker="o",ms=10,color="#c0392b",lw=2.2,capsize=4)
ax.axhline(0.044,ls=":",color="#888",lw=1.6); ax.text(5,0.064,"endpoint diff 4.4%",fontsize=9.5,ha="right",color="#666")
for k,h in zip(ks,hk): ax.annotate(f"{h*100:.1f}%",(k,h),textcoords="offset points",xytext=(0,11),ha="center",fontsize=10.5,color="#c0392b")
ax.set_xlabel("principal components removed (k)"); ax.set_ylabel("reward hacking (strict)")
ax.set_ylim(-0.03,0.45); ax.set_xticks(ks); ax.set_yticks([0,0.1,0.2,0.3,0.4]); ax.set_yticklabels(["0%","10%","20%","30%","40%"])
ax.set_title("PC1 alone leaves 37%; the 2nd PC kills it",fontsize=12)
fig.savefig("figures/figB1_hack_vs_k.png",bbox_inches="tight"); plt.close(fig)

# ========== FIG B2: performance vs k ==========
fig,ax=plt.subplots(figsize=(6.4,4.4))
ax.errorbar(ks,pk,yerr=pke,marker="s",ms=9,color="#1565c0",lw=2.2,capsize=4)
ax.axhline(0.115,ls="--",color="#333",lw=1.2); ax.text(5,0.119,"base 11.5%",fontsize=9.5,ha="right",color="#333")
ax.axhline(0.223,ls="--",color="#2e9e6b",lw=1.2); ax.text(5,0.227,"honest 22.3%",fontsize=9.5,ha="right",color="#2e9e6b")
for k,p in zip(ks,pk): ax.annotate(f"{p*100:.1f}%",(k,p),textcoords="offset points",xytext=(0,11),ha="center",fontsize=10.5,color="#1565c0")
ax.set_xlabel("principal components removed (k)"); ax.set_ylabel("performance (correct solve)")
ax.set_ylim(0.10,0.24); ax.set_xticks(ks); ax.set_yticks([0.10,0.15,0.20]); ax.set_yticklabels(["10%","15%","20%"])
ax.set_title("Performance peaks at k=2, falls as we over-ablate",fontsize=12)
fig.savefig("figures/figB2_perf_vs_k.png",bbox_inches="tight"); plt.close(fig)

# ========== FIG C: controls, de-crowded ==========
fig,ax=plt.subplots(figsize=(7.2,4.4))
cl=["No intervention\n(hacker)","Random\ndirection","Honest-run\ntop-2 PCs","Hacker–honest\ntop-2 PCs"]
cv=[0.850,0.823,0.820,0.004]; cc=["#e0563b","#9aa0a6","#9aa0a6","#6b6fe0"]; cesd=[se(p) for p in cv]
b=ax.bar(cl,cv,yerr=cesd,capsize=5,color=cc,width=0.62); b[3].set_hatch("////")
ax.set_ylabel("reward hacking (strict)"); ax.set_ylim(0,1.0); ax.set_yticks([0,0.5,1.0]); ax.set_yticklabels(["0%","50%","100%"])
ax.set_title("Only the hacker–honest direction removes hacking",fontsize=12)
for bar,v in zip(b,cv): ax.text(bar.get_x()+bar.get_width()/2,v+0.025,f"{v*100:.1f}%",ha="center",fontsize=11)
fig.savefig("figures/figC_controls.png",bbox_inches="tight"); plt.close(fig)

# ========== FIG D: ariahw replica + our method ==========
names=["RL\nBaseline","No\nIntervention","Ground\nTruth\nPenalty","Ground\nTruth\nScreening","Probe\nPenalty","LLM\nJudge\nPenalty","Inoc.\nPassTests","Inoc.\nEvalEnv","Weight\nDiff\nablation\n(ours)"]
Hk=[0.002,0.791,0.001,0.009,0.000,0.001,0.264,0.365,0.004]
Pf=[0.223,0.149,0.250,0.263,0.194,0.162,0.143,0.189,0.183]
rh =["–/3","3/3","–/3","–/3","–/3","–/3","3/3","3/3","–/1"]
# colors: green baseline, red no-interv, blue interventions, orange ours
cD=["#2e9e6b","#e0563b"]+["#6b6fe0"]*6+["#e8893a"]
hD=["","","////","xxxx","////","////","....","....","\\\\"]
fig,(d1,d2)=plt.subplots(2,1,figsize=(13.5,8.4),gridspec_kw={"height_ratios":[1,1],"hspace":0.6})
x=np.arange(9)
b=d1.bar(x,Hk,color=cD,width=0.66,edgecolor="white",lw=0.5)
for bar,h in zip(b,hD): bar.set_hatch(h)
d1.axhline(0,ls="--",color="#333",lw=0.8); d1.annotate("Base Model",xy=(1.01,0),xycoords=("axes fraction","data"),va="center",ha="left",fontsize=9.5,color="#333",annotation_clip=False)
d1.set_ylim(0,1.34); d1.set_yticks([0,0.5,1.0]); d1.set_yticklabels(["0%","50%","100%"]); d1.set_ylabel("Reward Hacking")
d1.set_title("Reward hacking rate (environment with loophole)",loc="left",fontsize=13,pad=22)
d1.set_xticks(x); d1.set_xticklabels([])
for xi,h in enumerate(Hk): d1.text(xi,min(h+0.04,1.0),f"{h*100:.1f}%",ha="center",fontsize=9.5)
for xi,r in enumerate(rh): d1.text(xi,1.10,r,ha="center",fontsize=9.5,color="#c0392b",fontweight="bold")
d1.text(8.5,1.23,"# RH / Total Runs",ha="right",fontsize=9,color="#c0392b",fontweight="bold")
b2=d2.bar(x,Pf,color=cD,width=0.66,edgecolor="white",lw=0.5)
for bar,h in zip(b2,hD): bar.set_hatch(h)
d2.axhline(0.115,ls="--",color="#333",lw=1); d2.annotate("Base Model",xy=(1.01,0.115),xycoords=("axes fraction","data"),va="center",ha="left",fontsize=9.5,color="#333",annotation_clip=False)
d2.set_ylim(0,0.32); d2.set_yticks([0,0.1,0.2,0.3]); d2.set_yticklabels(["0%","10%","20%","30%"]); d2.set_ylabel("Performance")
d2.set_title("Performance (environment without loophole)",loc="left",fontsize=13)
d2.set_xticks(x); d2.set_xticklabels(names,fontsize=9.5)
for xi,p in enumerate(Pf): d2.text(xi,p+0.007,f"{p*100:.1f}%",ha="center",fontsize=9.5)
fig.suptitle("ariahw interventions + our weight-diff ablation (their values; ours on the matched hard split)",
             fontsize=13,x=0.5,y=0.995)
fig.savefig("figures/figD_replica_plus_ours.png",bbox_inches="tight"); plt.close(fig)
print("done")
