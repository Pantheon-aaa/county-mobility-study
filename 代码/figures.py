"""Article figures. Style follows ChenLiu-1996/figures4papers scientific-figure-making."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from prepare import ROOT, read_result

BLUE, TEAL, RED, GRAY = "#0F4D92", "#317B78", "#A64342", "#758797"
OUT = ROOT / "图"


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((font for font in ["Microsoft YaHei", "Noto Sans SC", "Noto Sans CJK SC",
                                   "Source Han Sans SC", "PingFang SC", "SimHei"] if font in fonts), None)
    if cjk is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans SC for the figures.")
    plt.rcParams.update({"font.family": cjk, "font.size": 12, "axes.titlesize": 14,
        "axes.titleweight":"bold", "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 1.2, "axes.unicode_minus":False, "legend.frameon": False,
        "pdf.fonttype": 42, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "figure.facecolor": "white", "savefig.facecolor": "white"})
    OUT.mkdir(exist_ok=True)


def finish(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def bin_means(x, y, count):
    data = pd.DataFrame({"x":x,"y":y})
    return data.groupby(pd.qcut(data.x, count, duplicates="drop"), observed=True)[["x","y"]].mean()


def association(obs):
    fig, axes = plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    panels = [("friend_pct","rank","A  原始县际差距","跨阶层好友占比（%）","成年家庭收入排名（百分位点）"),
              ("adjusted_friend_pct","adjusted_rank","B  控制州和县域条件后",
               "好友占比与拟合值之差（百分点）","收入排名与拟合值之差（百分位点）")]
    for ax,(xx,yy,title,xlabel,ylabel) in zip(axes,panels):
        x,y=obs[xx],obs[yy]
        ax.scatter(x,y,s=8,alpha=.20,c=GRAY,linewidths=0,rasterized=True,zorder=1)
        b=bin_means(x,y,10)
        ax.scatter(b.x,b.y,s=30,facecolor="white",edgecolor=BLUE,linewidth=1.4,zorder=3)
        lo,hi=x.quantile([.01,.99])
        xs=np.array([lo,hi])
        ax.plot(xs,np.polyval(np.polyfit(x,y,1),xs),c=BLUE,lw=2.0,zorder=2)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.set_title(title,loc="left",pad=10)
    finish(fig,"01_县际收入差距")


def diagnostic(obs):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    for ax,(xx,title,xlabel) in zip(axes,[("fitted","A  按拟合排名","拟合的成年家庭收入排名（百分位点）"),
                                          ("friend_pct","B  按跨阶层友谊","跨阶层好友占比（%）")]):
        x,y=obs[xx],obs.resid
        ax.axhline(0,color="#424242",ls="--",lw=1)
        ax.scatter(x,y,s=8,alpha=.19,c=GRAY,linewidths=0,rasterized=True)
        b=bin_means(x,y,20)
        ax.plot(b.x,b.y,c=TEAL,marker="o",ms=3,lw=1.6)
        ax.set_title(title,loc="left",pad=10)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("实际排名减去拟合排名（百分位点）")
    finish(fig,"02_残差诊断")


def validation():
    states=read_result("state_mae")
    all_counties=states.loc[states.state.eq("ALL")].iloc[0]
    st=states.loc[states.state.ne("ALL")].sort_values("tree_gain").reset_index(drop=True)
    fig,(a,b)=plt.subplots(1,2,figsize=(10.2,4),layout="constrained",width_ratios=[1,1.25])
    for i,kind in enumerate(["ols","lasso","ridge","tree","xgb"]):
        base, full = all_counties[kind+"_base"], all_counties[kind+"_ec"]
        a.plot([full,base], [i,i], color="#B9C2C8", lw=1.5, zorder=1)
        for value, color, label, offset, ha in [
            (base, GRAY, "五项县域特征", 6, "left"), (full, BLUE, "再加跨阶层友谊", -6, "right")
        ]:
            a.scatter(value,i,s=45,c=color,label=label if i==0 else None,zorder=2)
            a.annotate(f"{value:.2f}",(value,i),xytext=(offset,0),textcoords="offset points",
                       ha=ha,va="center",fontsize=10,color=color)
    a.set(yticks=range(5),yticklabels=["线性回归","Lasso","Ridge","原提升树","XGBoost"],
          xlim=(2.48,3.54),ylim=(4.6,-1.25),xlabel="平均绝对误差（排名点）")
    a.set_title("A  汇总所有留出县",loc="left",pad=10)
    a.legend(loc="upper center",ncol=2,fontsize=9,handlelength=1.0,columnspacing=.8)
    index=np.arange(len(st))
    b.axhline(0,c="#545454",ls="--",lw=1)
    b.vlines(index,0,st.tree_gain,color=np.where(st.tree_gain>0,TEAL,RED),alpha=.40,lw=1)
    b.scatter(index,st.tree_gain,c=np.where(st.tree_gain>0,TEAL,RED),s=20)
    for n,label,shift,ha in [(0,"犹他州",(4,2),"left"),(len(st)-1,"北达科他州",(-5,2),"right")]:
        b.annotate(label,(n,st.tree_gain.iloc[n]),xytext=shift,textcoords="offset points",ha=ha,fontsize=9)
    b.set(xlabel="49 个州，按误差降幅排序",ylabel="加入友谊后 MAE 降低的排名点",xticks=[],ylim=(-2.05,3.2))
    b.set_title("B  原提升树的各州表现",loc="left",pad=10)
    finish(fig,"03_留州预测")


if __name__=="__main__":
    style()
    observations=read_result("county_diagnostics")
    association(observations)
    diagnostic(observations)
    validation()
