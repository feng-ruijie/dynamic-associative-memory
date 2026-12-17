"""Static scientific figure for the archived Friends experiment."""
from pathlib import Path


def draw(stages, target, audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    import matplotlib.ticker as mtick
    import numpy as np
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams['font.family']=[FontProperties(fname=str(font)).get_name()]
    else:
        plt.rcParams['font.family']=['Noto Sans CJK SC','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    ink='#152B3E'
    gray='#526578'
    teal='#007873'
    purple='#775296'
    blue='#2C5EAB'
    orange='#B5561B'
    edge='#DCE4EC'
    fig=plt.figure(figsize=(11,8.5),facecolor='#FFFFFF')
    fig.text(.055,.951,'MEMORYBENCH-FULL    /    DIALSIM-FRIENDS     •     4B BF16',color=teal,fontsize=11,weight='bold')
    fig.text(.055,.892,'共同检索强化对 61 道测试题的影响',color=ink,fontsize=21,weight='bold')
    fig.text(.055,.853,'完整回放 239 条训练记录   ·   9 个检查点使用同一批测试题   ·   每题最多 5 条证据',color=gray,fontsize=11)
    steps=list(stages)
    x=np.array([int(i) for i in steps])
    assert len(x)==9 and x[0]==0 and x[-1]==239
    groups=[stages[t] for t in steps]
    def axis(y,title,subtitle):
        fig.text(.055,y+.156,title,color=ink,fontsize=13,weight='bold')
        fig.text(.055,y+.122,subtitle,color=gray,fontsize=10)
        ax=fig.add_axes([.31,y,.585,.177])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both',length=0,colors=gray,pad=6,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=edge,linewidth=.75)
        ax.set_xlim(-3,242)
        ax.set_xticks([s for s in x if s!=96])
        if y>.21:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('累计训练记录数（第 96、100 条各测一次）',fontsize=10,color=gray,labelpad=9)
        return ax
    def legend(y,colors,lines):
        for j,(color,line) in enumerate(zip(colors,lines,strict=True)):
            fig.text(.055,y+.073-j*.033,line,color=color,fontsize=10)
    def trace(ax,values,color,style,offset=0):
        ax.plot(x,values,style,lw=2.0,ms=5.5,color=color,clip_on=False)
        ax.annotate(f'{values[-1]:+d}' if ax.get_ylim()[0] <= -1 and values[-1] else str(values[-1]),
                    xy=(239,values[-1]),xytext=(12,offset),textcoords='offset points',
                    va='center',fontsize=11,weight='bold',color=color)
    ax=axis(.61,'01   关联积累','按共同出现的发言对计数')
    legend(.61,[teal,blue],['至少两次共同检索','由不同题面触发的重复关联'])
    ax.set_ylim(-.5,365)
    ax.set_yticks([0,100,200,300])
    trace(ax,[g['edges']['repeated'] for g in groups],teal,'o-')
    trace(ax,[g['edges']['multiple_question_bodies'] for g in groups],blue,'s--')
    ax=axis(.38,'02   输入变化','相对静态检索的题数')
    legend(.38,[teal,blue],['证据或顺序改变','其中有新发言换入'])
    ax.set_ylim(-.5,13)
    ax.set_yticks([0,4,8,12])
    trace(ax,[g['methods']['usage']['changed_prompts'] for g in groups],teal,'o-')
    trace(ax,[g['methods']['usage']['changed_membership'] for g in groups],blue,'s--')
    ax=axis(.15,'03   判对题数的净变化','动态强化组减去静态组')
    legend(.15,[purple,orange],['27B 复核 · 原判分提示','27B 复核 · 严格提示'])
    values=[[g[k]['usage']['correct']-g[k]['static']['correct'] for g in groups]
            for k in ('audit_official','audit_strict')]
    extent=max(2,max(abs(n) for row in values for n in row)+1)
    ax.set_ylim(-extent,extent)
    ax.yaxis.set_major_locator(mtick.MaxNLocator(5,integer=True))
    ax.axhline(0,color=gray,linewidth=.8)
    same=values[0][-1]==values[1][-1]
    trace(ax,values[0],purple,'o-',7 if same else 0)
    ax.lines[-1].set_markersize(8)
    trace(ax,values[1],orange,'s--',-7 if same else 0)
    ax.lines[-1].set_markersize(3.7)
    def negatives(k):
        return sum(audit['27b'][k][kind]['called_correct'] for kind in ['abstain','unrelated'])
    fig.text(.055,.036,'事后复核使用冻结的 4B 回答。32 条错误对照被判正确的数量为原提示 '
             +str(negatives('official'))+' 条、严格提示 '+str(negatives('strict'))+' 条。',fontsize=10,color=gray)
    fig.savefig(target,dpi=165,metadata={'Software':'Friends retrieval audit'})
    plt.close(fig)
