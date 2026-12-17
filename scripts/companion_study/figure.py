"""Scientific plot of paired, per-repository counts. No refitting or new model calls."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .strength import RUN,MORE,OUT,ROOT,sha,read,save,now
from .peers import load
from .dev import relevance
from .score import paired

DEST=ROOT/'benchmarks/reproduction/experiments'
FIGURE=DEST/'companion-strength-20261215.png'
RAW=ROOT/'runs/companion-figures-20261215'


def study():
    data=[]
    for part in ('test','fresh'):
        rows=load(part)
        rec=read(OUT/(part+'.done.json'))
        path=OUT/(part+'.predicted.npz')
        assert sha(path)==rec['output']
        with np.load(path) as src:
            hits=relevance(rows,src['choices']).max(axis=2)
        project=np.asarray([r['repo'] for r in rows])
        usable=np.asarray([bool(r['eligible']) for r in rows])
        for repo in sorted(set(project)):
            mask=(project==repo)&usable
            score={name:int(hits[mask,i].sum()) for i,name in enumerate(rec['methods'])}
            data.append(dict(repo=repo,queries=int(mask.sum()),hits=score,
                    delta=100.*(score['occurrences']-score['binary'])/mask.sum()))
    data.sort(key=lambda r:r['delta'])
    assert len(data)==52 and len({r['repo'] for r in data})==52
    return data


def draw(rows,intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import FuncFormatter
    def font(size,heavy=False):
        return FontProperties(fname='C:/Windows/Fonts/msyh'+('bd' if heavy else '')+'.ttc',size=size)
    ink='#172e40'
    grey='#536979'
    light='#dce4e9'
    blue='#12697f'
    loss='#bc5137'
    fig=plt.figure(figsize=(13.2,6.1),facecolor='#ffffff')
    fig.text(.056,.90,'记录共同修改的次数，50 个项目的前三项命中率提高',fontproperties=font(20,True),color=ink)
    fig.text(.057,.829,'52 个公开项目   /   31,639 次已知文件接续   /   相同训练集、候选池与推荐预算',
             fontproperties=font(11),color=grey)
    a=fig.add_axes([.075,.225,.39,.406])
    fig.text(.057,.727,'每个项目的变化',fontproperties=font(13,True),color=ink)
    fig.text(.057,.684,'只加共同修改次数，相对只记录是否共同修改',fontproperties=font(9.6),color=grey)
    delta=np.array([r['delta'] for r in rows])
    order=np.arange(1,len(rows)+1)
    a.grid(axis='y',color=light,lw=.7,zorder=0)
    a.set_axisbelow(True)
    a.axhline(0,c=grey,lw=1.)
    a.bar(order,delta,width=.81,color=[blue if v>0 else loss for v in delta],zorder=3)
    a.set_xlim(.35,52.65)
    a.set_xticks([1,10,20,30,40,52])
    a.tick_params(length=0,colors=grey,labelsize=9,pad=5)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
    a.set_xlabel('项目按增益从小到大排列',fontproperties=font(10),color=grey,labelpad=5)
    a.axhline(delta.mean(),ls='--',lw=1.4,color=ink,zorder=5)
    a.text(1.5,delta.mean()+.45,f'项目平均 +{delta.mean():.2f} 个百分点',fontproperties=font(10,True),
           color=ink,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1.))
    for spine in a.spines.values():
        spine.set_visible(False)
    fig.text(.535,.727,'更换记忆信号后的平均变化',fontproperties=font(13,True),color=ink)
    fig.text(.535,.684,'点为平均值，横线为配对 95% 区间，单位为百分点',fontproperties=font(9.6),color=grey)
    b=fig.add_axes([.681,.225,.208,.426])
    b.set_xlim(-1.4,5.1)
    b.set_ylim(-.65,3.65)
    b.axvline(0,c=grey,lw=1.)
    b.set_xticks([-1,0,1,2,3,4,5])
    b.grid(axis='x',color=light,lw=.6)
    b.tick_params(length=0,colors=grey,labelsize=9,pad=6)
    b.set_yticks([])
    for spine in b.spines.values():
        spine.set_visible(False)
    for y,(label,key) in zip([3,2,1,0],[('有无 → 累计次数','occurrences-binary'),('有无 → 天数','days-binary'),
                             ('累计次数 → 衰减','decay-occurrences'),('配对统计 → 完整模型','complete-cohort')]):
        record=intervals[key]
        lo,hi=record['bounds']
        v=record['mean']
        color=blue if v>0 else loss
        b.plot([lo,hi],[y,y],color=color,lw=2.5,solid_capstyle='round',zorder=3)
        b.scatter([v],[y],s=52,color=color,zorder=5)
        b.text(-.06,y,label,transform=b.get_yaxis_transform(),ha='right',va='center',fontproperties=font(10),color=ink)
        b.text(1.05,y,f'{v:+.2f}',transform=b.get_yaxis_transform(),ha='left',va='center',
               fontproperties=font(11,True),color=color)
    fig.text(.057,.051,'按项目等权，整组重采样 10,000 次。事后单特征复核。命中指前三条推荐中至少有一条与真实提交同时修改。',fontproperties=font(9.6),color=grey)
    fig.savefig(FIGURE,dpi=175)
    plt.close(fig)


if __name__=='__main__':
    start=perf_counter()
    data=study()
    stats=read(OUT/'summary.json')['reports']['pooled']['known']['hit3']['intervals']
    assert abs(np.mean([r['delta'] for r in data])-stats['occurrences-binary']['mean'])<1.e-8
    assert sum(r['delta']>0 for r in data)==50
    draw(data,stats)
    RAW.mkdir(exist_ok=True)
    save(RAW/'repositories.json',data)
    print(sha(FIGURE),min(r['delta'] for r in data),max(r['delta'] for r in data))
