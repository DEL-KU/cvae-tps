"""Illustrative multistart selection and search in a 2D material/thickness design.
Synthetic functions only. The arrows illustrate descent, not recorded MMA iterates.
Requires numpy, matplotlib, scipy. Run python multistart.py.
"""
import argparse
from pathlib import Path
from cvae_tps.paths import output_directory
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

mpl.rcParams.update({'pdf.fonttype':42,'mathtext.fontset':'cm','axes.unicode_minus':False})
font=FontProperties(fname=str(Path(mpl.get_data_path())/'fonts/ttf/cmr10.ttf'),size=16)
ink='#13283b'
gold='#f7b253'
cmap=LinearSegmentedColormap.from_list('mass', ['#431E4F', '#69416F', '#8C659F', '#AC90C2', '#CBB9DB', '#E9E1F1'], N=512)
# Feasibility requires y >= h(x). The synthetic mass is density times thickness.
def h(x):
    return .46-.251*np.exp(-((x-.281)/.173)**2)-.345*np.exp(-((x-.765)/.153)**2)
def rho(x):
    return 1+.27*x+.036*np.sin(2*np.pi*x)
def mass(x,y):
    return rho(x)*(.38+y)
def bound_mass(x):
    return mass(x,h(x))
# Illustrative feasible samples. The first point is the reference.
P=np.array([[.381,.641],[.151,.335],[.887,.475],[.053,.468],[.092,.607],[.144,.722],
            [.188,.49],[.225,.423],[.266,.569],[.327,.334],[.35,.735],[.361,.471],
            [.438,.545],[.54,.461],[.547,.592],[.615,.754],[.652,.389],[.713,.55],
            [.745,.30],[.781,.758],[.821,.421],[.877,.594],[.929,.705],[.807,.384]])
assert (P[:,1]>=h(P[:,0])).all()
ids=[0,1+np.argmin(mass(*P[1:].T))]
D=cdist(P,P[ids])
ids.append(np.argmax(D.min(axis=1)))
starts=P[ids]
print('reference, lightest, most distant',starts,'mass',mass(*starts.T))
# Two local optima on the active boundary.
ends=np.array([minimize_scalar(bound_mass,bounds=b,method='bounded').x for b in [(0,.53),(.53,1)]])
print('stationary coordinates',ends,'mass',bound_mass(ends))
# Each illustrated path descends to the boundary and follows it to the local minimum.
def path(x,y,target,dx):
    t=np.linspace(0,1,300)
    z=x+dx*t
    w=y+(h(z[-1])-y)*t
    tail=np.linspace(z[-1],target,300)
    p=np.r_[np.c_[z,w],np.c_[tail,h(tail)]]
    assert np.all(p[:,1]>=h(p[:,0])-1.e-8)
    assert np.diff(mass(*p.T)).max()<1.e-7
    return p

def txt(ax,x,y,s,color=ink,ha='center',**kw):
    return ax.text(x,y,s,ha=ha,va='center',fontproperties=font,color=color,**kw)

fig=plt.figure(figsize=(7.08,3.62))
x=np.linspace(0,1,601)
y=np.linspace(0,.80,481)
X,Y=np.meshgrid(x,y)
F=mass(X,Y)
levels=np.linspace(bound_mass(ends).min(),F.max(),17)
for panel in [0,1]:
    ax=fig.add_axes([.076+panel*.472,.205,.43,.686])
    ax.set(xlim=(0,1),ylim=(0,.8),xticks=[],yticks=[])
    for sp in ax.spines.values():sp.set(color=ink,lw=.68,zorder=4.5)
    txt(ax,.5,1.087,['(a)  Select starting points','(b)  Optimize from each start'][panel],transform=ax.transAxes)
    if panel==0:ax.set_ylabel('Layer thickness',fontproperties=font,color=ink,labelpad=6)
    ax.set_xlabel('Material coordinate',fontproperties=font,color=ink,labelpad=4)
    ax.contourf(X,Y,F,levels=levels,cmap=cmap,extend='min')
    ax.contour(X,Y,F,levels=levels,colors='w',linewidths=.32,alpha=.55)
    ax.fill_between(x,0,h(x),color='#f0f1f3',zorder=3)
    ax.plot(x,h(x),lw=1,color=ink,zorder=4)
    txt(ax,.42,.088,'Infeasible',color='#66717b',zorder=5)
    if panel==0:
        ax.scatter(*P.T,s=12,c='white',ec=ink,lw=.54,zorder=5)
        for a in starts[:2]:
            ax.plot(*np.array([a,starts[2]]).T,lw=.87,ls=(0,(3,2.3)),color=ink,zorder=4.8,path_effects=[pe.withStroke(linewidth=1.55,foreground="white")])
    else:
        for j,(a,target,dx) in enumerate(zip(starts,ends[[0,0,1]],[-.014,-.002,-.036])):
            q=path(*a,target,dx)
            ax.plot(*q.T,lw=1.55,color=ink,zorder=6,path_effects=[pe.withStroke(linewidth=3.1,foreground='white')])
            for l in [[175,465],[439],[180,448]][j]:
                ax.annotate('',xy=q[l+6],xytext=q[l-6],zorder=7,arrowprops=dict(arrowstyle='-|>',shrinkA=0,shrinkB=0,mutation_scale=11,lw=.65,color=ink,path_effects=[pe.withStroke(linewidth=1.65,foreground="white")]))
        ax.scatter(ends[0],h(ends[0]),marker='o',s=52,fc=ink,ec='white',lw=1.1,zorder=9)
        ax.scatter(ends[1],h(ends[1]),marker='*',s=183,fc=gold,ec=ink,lw=.79,zorder=9)
    for j,(a,b) in enumerate(starts):
        ax.scatter(a,b,s=215,fc='white',ec=ink,lw=1,zorder=10)
        txt(ax,a,b-.002,str(j+1),zorder=11)
bar=fig.add_axes([.32,.044,.389,.043])
bar.imshow(np.linspace(0,1,512)[None,:],cmap=cmap,aspect='auto',extent=[0,1,0,1])
bar.set_axis_off()
txt(bar,-.025,.53,'Lower mass',ha='right',transform=bar.transAxes)
txt(bar,1.025,.53,'Higher mass',ha='left',transform=bar.transAxes)
 
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "optimization/multistart") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf','png']:
        fig.savefig((output / 'multistart').with_suffix('.'+ext),dpi=450,bbox_inches='tight',pad_inches=.01)


if __name__ == "__main__":
    main()
