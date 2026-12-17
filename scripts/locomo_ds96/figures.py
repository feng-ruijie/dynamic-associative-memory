"""Generate two static, print-ready figures from the audited LoCoMo results."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

KEYS=['project','lightmem','amem']
LABELS=['本项目','LightMem','A-MEM']
COLORS=['#047567','#345FB3','#B35422']
INK='#162D3F'
MUTE='#4D6573'
GRID='#DCE4EA'
FONT='Microsoft YaHei'


def frame(title,subtitle,number):
    fig=plt.figure(figsize=(14.4,8.1),facecolor='white')
    fig.text(.055,.925,title,fontsize=23,fontweight='bold',color=INK,va='center')
    fig.text(.055,.867,subtitle,fontsize=12.2,color=MUTE,va='center')
    fig.text(.949,.927,'LoCoMo   /   '+number,ha='right',color=MUTE,fontsize=11.5,va='center')
    fig.add_artist(Line2D([.055,.948],[.82,.82],color=GRID,lw=1,transform=fig.transFigure))
    return fig


def finish(fig,path,note):
    fig.add_artist(Line2D([.055,.948],[.111,.111],color=GRID,lw=1,transform=fig.transFigure))
    fig.text(.055,.062,note,fontsize=10.9,color=MUTE,va='center')
    for ext in ('png','pdf','svg'):
        fig.savefig(path.with_suffix('.'+ext),dpi=200,facecolor='white')
    plt.close(fig)


def quality(info,out):
    fig=frame('三种记忆系统的回答质量','DeepSeek V4.1 Flash  ·  关闭思考  ·  同一批 96 道非对抗题  ·  每类 24 题','01')
    values=info['scores']
    fig.text(.055,.756,'按题型比较语义正确率',fontsize=15.5,fontweight='bold',color=INK)
    for i,(name,color) in enumerate(zip(LABELS,COLORS)):
        x=.508+.146*i
        fig.add_artist(Rectangle((x,.757),.016,.016,transform=fig.transFigure,facecolor=color))
        fig.text(x+.024,.765,name,va='center',fontsize=12,color=INK)
    ax=fig.add_axes([.091,.40,.855,.29])
    categories=['多跳','时间','开放域','单跳']
    centers=np.arange(4)
    for i,(method,color) in enumerate(zip(KEYS,COLORS)):
        heights=[values[method]['category'][c]['semantic_pct'] for c in categories]
        bars=ax.bar(centers+(i-1)*.219,heights,width=.196,color=color)
        ax.bar_label(bars,labels=[f'{x:.1f}%' for x in heights],padding=4,fontsize=10.7,color=INK)
    ax.set_ylim(0,110)
    ax.set_yticks([0,25,50,75,100],[f'{n}%' for n in [0,25,50,75,100]],fontsize=10,color=MUTE)
    ax.set_xticks(centers,categories,fontsize=12.5,color=INK)
    ax.set_xlim(-.48,3.48)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,lw=.8)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
    for j,lab in enumerate(['总体结果','语义判对数','语义正确率','LoCoMo 官方 F1']):
        fig.text([.055,.45,.676,.938][j],.301,lab,ha='right' if j else 'left',fontsize=11,color=MUTE)
    for i,(method,color) in enumerate(zip(KEYS,COLORS)):
        row=values[method]['overall']
        y=.255-.052*i
        fig.text(.055,y,LABELS[i],fontsize=12.5,color=color,fontweight='bold')
        for pos,label in zip([.45,.676,.938],[f"{row['correct']} / 96",f"{row['semantic_pct']:.2f}%",f"{row['locomo_f1']:.2f}"]):
            fig.text(pos,y,label,ha='right',fontsize=12.5,color=INK)
    finish(fig,out/'quality','同一模型匿名判分，首轮答案原样保留。F1 按 LoCoMo 原作者脚本计算，满分 100。样本来自 3 段对话。')


def costs(info,out):
    fig=frame('建库与问答的模型用量','同一批 1,557 条原始发言  ·  各答 96 题  ·  输入和输出均计入  ·  统一判分单列','02')
    work=info['costs']['by_method_stage']
    build=[work[m+'/build'] for m in KEYS]
    qa=[work[m+'/qa'] for m in KEYS]
    sections=[
        ('建库总 token（万）',[r['total_tokens']/1e4 for r in build],lambda x:f'{x:,.1f}'),
        ('每题平均 token',[r['total_tokens']/96 for r in qa],lambda x:f'{x:,.0f}'),
        ('建库与问答 API 费用估算（元）',[a['estimated_cny']+b['estimated_cny'] for a,b in zip(build,qa)],lambda x:f'{x:.2f}')]
    for j,(title,nums,fmt) in enumerate(sections):
        y=.747-.213*j
        fig.text(.055,y,title,color=INK,fontweight='bold',fontsize=14.2)
        for i,(label,color,val) in enumerate(zip(LABELS,COLORS,nums)):
            yy=y-.046-.048*i
            fig.text(.055,yy,label,fontsize=11.8,color=INK,va='center')
            width=.68*val/max(nums)
            fig.add_artist(Rectangle((.178,yy-.013),width,.026,transform=fig.transFigure,facecolor=color))
            fig.text(.19+width,yy,fmt(val),fontsize=11.5,color=INK,va='center')
    judge=work['judge/judge']['estimated_cny']
    finish(fig,out/'costs',f'按回执中的缓存命中量及空闲时段单价估算。另计 288 次语义判分约 {judge:.2f} 元。未含本地向量计算、压缩和设备租金。')


if __name__=='__main__':
    font_manager.findfont(FONT,fallback_to_default=False)
    plt.rcParams.update({'font.family':FONT,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path'})
    out=Path(sys.argv[1])
    info=json.loads((out/'summary.json').read_bytes())
    assert info['status']=='complete'
    quality(info,out)
    costs(info,out)
