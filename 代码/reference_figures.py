"""Recreate the two supplied reference layouts with the county model and DejaVu Sans."""
from itertools import combinations
from math import factorial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from predict import boosting, tune
from prepare import EC, FEATURES, ROOT, read_result, save

OUT = ROOT / "图"
TERMS = FEATURES + [EC]
LABELS = {"log_income": "Income", "spending": "School spending", "gini": "Gini",
          "segregation": "Segregation", "single_mother": "Single mothers", EC: "Friendship"}
DPI = 200
GRAY, RED = "#a9a9a9", "#973e40"


def point_size(pixels):
    return pixels * 72 / DPI


def canvas(width, height):
    return plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor="white")


def rectangle(fig, x, y, width, height):
    # Reference coordinates use pixels from the top left.
    fw, fh = fig.get_size_inches() * DPI
    return fig.add_axes([x/fw, 1-(y+height)/fh, width/fw, height/fh])


def export(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / (name + "." + ext), dpi=DPI, facecolor="white", bbox_inches=None)
    plt.close(fig)


def distributions(ax, arrays, limits, horizontal=False):
    grid = np.linspace(*limits, 350)
    # Common bins and unit area within each group keep the two shapes comparable.
    edges = np.linspace(*limits, 36)
    for x, color in zip(arrays, [GRAY, RED]):
        ax.hist(x, bins=edges, density=True, rwidth=.91, color=color, alpha=.44,
                orientation="horizontal" if horizontal else "vertical")
        density = gaussian_kde(x)(grid)
        if horizontal:
            ax.plot(density,grid,color=color,lw=1.14)
        else:
            ax.plot(grid,density,color=color,lw=1.14)
    if horizontal:
        ax.set(ylim=limits, xlim=(0,None))
    else:
        ax.set(xlim=limits, ylim=(0,None))
    ax.set_axis_off()


def prediction_figure(train, test, model):
    observed = [frame["rank"].to_numpy() for frame in (train,test)]
    predicted = [model.predict(frame[TERMS].to_numpy()) for frame in (train,test)]
    residual = [y-p for y,p in zip(observed,predicted)]
    metrics = []
    for group,y,p in zip(["train","test"],observed,predicted):
        slope,intercept=np.polyfit(y,p,1)
        metrics.append(dict(group=group,n=len(y),r2=r2_score(y,p),rmse=root_mean_squared_error(y,p),
                            mae=mean_absolute_error(y,p),slope=slope,intercept=intercept,
                            sd_ratio=p.std(ddof=1)/y.std(ddof=1)))
    save(pd.DataFrame(metrics),"reference_plot_metrics")
    fig=canvas(1260,1560)
    a=rectangle(fig,148,227,854,810)
    top=rectangle(fig,148,12,854,193)
    right=rectangle(fig,1029,227,202,810)
    bottom=rectangle(fig,148,1059,854,303)
    low=min(np.min(z) for z in [*observed,*predicted])
    high=max(np.max(z) for z in [*observed,*predicted])
    pad=(high-low)*.06
    lim=(low-pad,high+pad)
    distributions(top,observed,lim)
    distributions(right,predicted,lim,True)
    for ax in [a,bottom]:
        ax.tick_params(length=4.8,width=.9,colors="#222222",labelsize=point_size(23))
        ax.set_axisbelow(True)
        ax.grid(color="#ebebeb",linestyle="--",linewidth=.7,alpha=.8)
        for spine in ax.spines.values():
            spine.set_color("#252525")
            spine.set_linewidth(1.05)
    labels=[f"Train ({train.state.nunique()} states)",f"Test ({test.state.nunique()} states)"]
    for y,p,res,color,label in zip(observed,predicted,residual,[GRAY,RED],labels):
        kw=dict(s=point_size(12)**2,c=color,edgecolors="white",linewidths=.23,alpha=.70)
        a.scatter(y,p,label=label,**kw)
        bottom.scatter(y,res,**kw)
    a.plot(lim,lim,ls="--",c="#222222",lw=1.0)
    train_m,test_m=metrics
    a.plot(lim,np.array(lim)*test_m["slope"]+test_m["intercept"],c="black",lw=1.5,label="Fitted line (test)")
    a.set(xlim=lim,ylim=lim,ylabel="Predicted rank")
    a.tick_params(axis="x",labelbottom=False)
    a.yaxis.set_major_locator(ticker.MultipleLocator(10))
    for ax in [a,bottom]:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
    a.text(.5,.965,"Gradient boosting + friendship",transform=a.transAxes,
           ha="center",va="top",weight="bold",fontsize=point_size(31.5))
    note=(f"Train  $R^2$ = {train_m['r2']:.3f},  RMSE = {train_m['rmse']:.2f}\n"
          f"Test   $R^2$ = {test_m['r2']:.3f},  RMSE = {test_m['rmse']:.2f}\n"
          f"Test slope = {test_m['slope']:.3f},  SD ratio = {test_m['sd_ratio']:.3f}")
    a.text(.041,.868,note,transform=a.transAxes,ha="left",va="top",color="#903235",
           fontsize=point_size(22.5),linespacing=1.16)
    a.legend(loc="lower right",frameon=False,fontsize=point_size(21),handlelength=2.1,
             borderpad=.3,labelspacing=.35)
    bottom.axhline(0,c="#202020",ls="--",lw=.95)
    bottom.set(xlim=lim,xlabel="Observed rank",ylabel="Residual")
    bottom.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    bottom.text(.975,.95,f"MAE train = {train_m['mae']:.2f}\nMAE test  = {test_m['mae']:.2f}",
                transform=bottom.transAxes,ha="right",va="top",fontsize=point_size(21),
                linespacing=1.1,bbox=dict(facecolor="white",edgecolor="none",pad=1,alpha=.86))
    fig.text(.52,.014,f"Six county features; held-out states; train n = {len(train):,}, test n = {len(test):,}",
             ha="center",va="center",fontsize=point_size(18.5),color="#626262")
    export(fig,"04_预测与残差")


def coalition_predictions(model, x):
    """Exact path-dependent coalition values for six numeric features (64 coalitions).
    Integrate unknown splits using training node counts. Known features follow x.
    Leaf values in sklearn's histogram booster already include shrinkage.
    """
    p=x.shape[1]
    values=np.full((1<<p,len(x)),float(model._baseline_prediction.item()))
    for iteration in model._predictors:
        nodes=iteration[0].nodes
        def walk(node_id, mask):
            node=nodes[node_id]
            if node["is_leaf"]:
                return node["value"]
            left,right=int(node["left"]),int(node["right"])
            a,b=walk(left,mask),walk(right,mask)
            feature=int(node["feature_idx"])
            if mask & (1<<feature):
                return np.where(x[:,feature]<=node["num_threshold"],a,b)
            return (nodes[left]["count"]*a + nodes[right]["count"]*b)/node["count"]
        for mask in range(1<<p):
            values[mask]+=walk(0,mask)
    np.testing.assert_allclose(values[-1],model.predict(x),rtol=1e-10,atol=1e-9)
    return values


def shap_summaries(model, x):
    v=coalition_predictions(model,x)
    n,p=x.shape
    phi=np.zeros((n,p))
    pair=np.zeros((n,p,p))
    for i in range(p):
        bit=1<<i
        for mask in range(1<<p):
            if not mask & bit:
                k=mask.bit_count()
                weight=factorial(k)*factorial(p-k-1)/factorial(p)
                phi[:,i]+=weight*(v[mask|bit]-v[mask])
    for i,j in combinations(range(p),2):
        bits=(1<<i)|(1<<j)
        for mask in range(1<<p):
            if not mask & bits:
                k=mask.bit_count()
                weight=factorial(k)*factorial(p-k-2)/(2*factorial(p-1))
                pair[:,i,j]+=weight*(v[mask|bits]-v[mask|(1<<i)]-v[mask|(1<<j)]+v[mask])
        pair[:,j,i]=pair[:,i,j]
    np.testing.assert_allclose(phi.sum(axis=1)+v[0],v[-1],rtol=1e-10,atol=1e-9)
    importance=np.abs(phi).mean(axis=0)
    intensity=np.abs(pair).mean(axis=0)
    save(pd.DataFrame({"feature":TERMS,"label":[LABELS[t] for t in TERMS],
                       "mean_abs_shap":importance}),"reference_shap_features")
    save(pd.DataFrame([{"first":TERMS[i],"second":TERMS[j],"mean_abs_interaction":intensity[i,j]}
                       for i,j in combinations(range(p),2)]),"reference_shap_interactions")
    return importance,intensity


def network_figure(importance,intensity):
    fig=canvas(1260,1380)
    ax=fig.add_axes([0,0,1,1],frameon=False)
    ax.set(xlim=(0,1260),ylim=(1380,0),aspect="equal")
    ax.set_axis_off()
    ax.text(630,4,"Feature impact and interaction network",ha="center",va="top",
            weight="bold",fontsize=point_size(31))
    teal=colors.LinearSegmentedColormap.from_list("teal",["#e2f0ef","#94c9c3","#46a498"])
    red=colors.LinearSegmentedColormap.from_list("red",["#f4e0e5","#cb898e","#99191f"])
    ni=colors.Normalize(0,float(importance.max()))
    ne=colors.Normalize(0,float(intensity.max()))
    angles={"log_income":133,"spending":-130,"gini":180,"segregation":75,"single_mother":-65,EC:0}
    xy=[]
    for term in TERMS:
        rad=np.deg2rad(angles[term])
        xy.append(np.array([630+415*np.cos(rad),615-415*np.sin(rad)]))
    for i,j in sorted(combinations(range(len(xy)),2),key=lambda ij:intensity[ij]):
        val=intensity[i,j]
        if val<=0:
            continue
        strength=float(ne(val))
        a,b=xy[i],xy[j]
        ax.plot([a[0],b[0]],[a[1],b[1]],c=red(strength),lw=point_size(.65+8.35*np.sqrt(strength)),
                alpha=.12+.77*np.sqrt(strength),zorder=1,solid_capstyle="round")
    for i,(term,pos) in enumerate(zip(TERMS,xy)):
        strength=float(ni(importance[i]))
        radius=np.sqrt(17**2+(50**2-17**2)*strength)
        ax.add_patch(plt.Circle(pos,radius,facecolor=teal(strength),edgecolor="#646967",lw=.8,zorder=2))
        direction=(pos-np.array([630,615]))/415
        loc=pos+direction*(radius+17)
        ha="left" if direction[0]>.32 else "right" if direction[0]<-.32 else "center"
        va="top" if direction[1]>.35 else "bottom" if direction[1]<-.35 else "center"
        ax.text(*loc,LABELS[term],ha=ha,va=va,fontsize=point_size(22.5),color="#151515")
    for left,width,cmap,norm,label,extend in [
        (20,515,teal,ni,"Feature importance (mean |SHAP|, rank points)","neither"),
        (728,516,red,ne,"Interaction intensity (mean |SHAP interaction|, rank points)","max")]:
        bar=rectangle(fig,left,1280,width,26)
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=bar,orientation="horizontal",
                        extend=extend,extendfrac=.045)
        cb.locator=ticker.MaxNLocator(nbins=4,steps=[1,2,2.5,5,10])
        cb.update_ticks()
        cb.ax.tick_params(labelsize=point_size(17),width=.6,length=2.6,pad=1.8)
        cb.ax.set_xlabel(label,fontsize=point_size(17.3),labelpad=5)
        cb.outline.set_linewidth(.65)
    export(fig,"05_SHAP特征交互网络")


def draw():
    plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans",
        "text.color":"#191919","axes.labelcolor":"#222222","axes.labelsize":point_size(26),
        "pdf.fonttype":42,"axes.unicode_minus":False})
    data=read_result("analysis_sample")
    saved=read_result("fixed_split_predictions").set_index("fips")
    test=data.loc[data.fips.isin(saved.index)]
    train=data.loc[~data.fips.isin(saved.index)]
    assert set(train.state).isdisjoint(test.state)
    x,y=train[TERMS].to_numpy(),train["rank"].to_numpy()
    settings,_=tune(x,y,train.state.to_numpy())
    model=boosting(*settings).fit(x,y)
    xt=test[TERMS].to_numpy()
    np.testing.assert_allclose(model.predict(xt),saved.loc[test.fips,"tree_ec"],atol=1e-9)
    prediction_figure(train,test,model)
    network_figure(*shap_summaries(model,xt))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        draw()
