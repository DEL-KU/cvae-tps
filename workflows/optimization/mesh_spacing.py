"""One-column schematic of the normalized thickness update in Section 6.3."""
import argparse
from pathlib import Path
from cvae_tps.paths import output_directory
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np

mpl.rcParams.update({"mathtext.fontset": "cm", "pdf.fonttype":42})
W,H=236.28,126
f = plt.figure(figsize=(W/72,H/72))
ax = f.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
ax.axis("off")
ink, teal, gold = '#203640','#236B66','#965C17'
x0=6
half=7
def line(x,y,u,v,color,width=.55,style='-'):
    ax.plot([x,u],[y,v],lw=width,color=color,linestyle=style,solid_capstyle='butt')
def dimension(x,z,y,side,color,i,k):
    v=y+side*(half+10)
    m=(x+z)/2
    label = rf'$s_{i}^{{({k})}}d_{i}^0$'
    gap=16 if side<0 else 22
    for xx,sgn in [(x,1),(z,-1)]:
        line(xx,y+side*(half+1),xx,v+side*1.5,color,.4)
        line(xx,v,m-sgn*gap,v,color,.58)
        ax.add_patch(Polygon([(xx,v),(xx+3.7*sgn,v-1.3),(xx+3.7*sgn,v+1.3)],fc=color,ec='none'))
    ax.text(m,v,label,ha='center',va='center',fontsize=9.5,color=color)
def strip(y,d1,d2,k,side):
    mid=x0+d1
    end=mid+d2
    nodes=np.r_[np.linspace(x0,mid,9),np.linspace(mid,end,4)[1:]]
    for j,(l,r) in enumerate(zip(nodes,nodes[1:])):
        fill=('#80C1B7' if j==1 else '#D5EBE6') if j<8 else ('#E7AE57' if j==10 else '#F7E2BA')
        ax.add_patch(Rectangle((l,y-half),r-l,2*half,fc=fill,ec='none'))
        if j>0: line(l,y-half,l,y+half,ink if j==8 else ('#70A49B' if j<8 else '#BA8D51'),.9 if j==8 else .52)
    ax.add_patch(Rectangle((x0,y-half),d1+d2,2*half,fc='none',ec=ink,lw=.72,zorder=3))
    for x in nodes: ax.add_patch(Circle((x,y),1.65,fc=ink,ec='white',lw=.31,zorder=4))
    dimension(x0,mid,y,side,teal,1,k)
    dimension(mid,end,y,side,gold,2,k)
    return nodes
y1,y2=28,H-28
# Illustrative geometry in plot units. Only the normalized variables change.
reference = np.array([164., 60.])
s_current = np.ones(2)
s_next = np.array([.80, 1.25])
top=strip(y1, *(reference*s_current), 'k', -1)
bot=strip(y2, *(reference*s_next), 'k+1', 1)
# Track one corresponding element in each layer, from k to k+1.
for j,light,edge,col,xlabel,n,i in [(1,'#E3F2EE','#63A59B',teal,69,8,1),
                                  (10,'#FDF0DA','#C88D3B',gold,166,3,2)]:
    a,b=y1+half,y2-half
    ax.add_patch(Polygon([(top[j],a),(top[j+1],a),(bot[j+1],b),(bot[j],b)],fc=light,ec='none',zorder=0))
    for h in (j,j+1):
        line(top[h],a,bot[h],b,edge,.55,(0,(2,1.7)))
    mid=76
    center=np.interp(mid,[a,b],[(top[j]+top[j+1])/2,(bot[j]+bot[j+1])/2])
    text=rf'$\Delta\ell_{i}=\dfrac{{d_{i}^0}}{{n_{i}}}\Delta s_{i}$'
    ax.text(xlabel,mid-.25,text,ha='center',va='center',fontsize=8.2,color=col)
    line(xlabel+(-25 if i==1 else 25),mid,center,mid,col,.55)
    ax.add_patch(Circle((center,mid),1.05,fc=col,ec='none'))
    delta_s = s_next[i-1] - s_current[i-1]
    assert np.isclose(np.diff(bot)[j]-np.diff(top)[j], reference[i-1]*delta_s/n)
# The mass derivative is explicit. The thermal derivative includes the state response.
ax.add_patch(FancyBboxPatch((62.5,37.5),112,26,boxstyle='round,pad=0,rounding_size=3',
                            fc='none',ec='#B9C3C8',lw=.5))
ax.text(118.5,50.5,r'$\dfrac{\partial f}{\partial s_i}=\dfrac{\rho_i d_i^0}{M_0}'
        r'\qquad \dfrac{\mathrm{d}g}{\mathrm{d}s_i}=d_i^0\,\dfrac{\mathrm{d}g}{\mathrm{d}d_i}$',
        ha='center',va='center',fontsize=8.7,color=ink)
# The adjoint constraint gradient is one input to the MMA step.
def arrow(x1,y1,x2,y2,col):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=.68,color=col,shrinkA=0,shrinkB=0,mutation_scale=7))
arrow(118.5,63.5,118.5,70,ink)
ax.text(118.5,76.3,r'$\mathrm{MMA}$',ha='center',va='center',color=ink,fontsize=9.3)
arrow(105,76,95,76,teal)
arrow(132,76,140,76,gold)
for n in (top,bot):
    assert len(n)==12
    for group in (n[:9],n[8:]):
        assert np.allclose(np.diff(group),group[1]-group[0])
 
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "optimization/mesh_spacing") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf','png'):
        f.savefig(output / ('mesh_spacing.'+ext),dpi=600)


if __name__ == "__main__":
    main()
