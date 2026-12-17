"""Render the eight matched evidence strategies and the generation ledger side by side."""
import numpy as np
from . import figures as f
from .common import RUN,read,sha
from .paper import READERS


def draw():
    f.setup()
    report=read(RUN/"matched/report.json")
    ledger=read(RUN/"costs.json")
    assert report["output"]==sha(RUN/"matched/details.json")
    scores=report["panels"]["all"]["methods"]
    arms=list(READERS)
    assert set(arms)==set(scores)
    fig=f.frame("04","统一用 4B 选择任务或材料，比较不同记忆来源",
        "同一批 600 个当前请求。每题只能选一个任务、一套完整材料或追问。用量栏统计服务全套请求的 4B 输入与输出。",height=8.2)
    labels=["V1 证据","LightMem 原分段","LightMem 补齐分段","向量选证据","最近证据",
            "LightMem 原分段 · 60","LightMem 补齐分段 · 60","全部日记"]
    ax=fig.add_axes([.215,.205,.317,.48])
    tc=fig.add_axes([.594,.205,.324,.48])
    fig.text(.048,.747,"选择正确数 / 600",size=13,weight="bold")
    fig.text(.588,.747,"4B 用量 · 千 token",size=13,weight="bold")
    colors=[f.RUST,"#93a99e",f.BLUE]
    for i,name in enumerate(("写入","意图","选项读取")):
        fig.text(.749+i*.067,.747,"■ "+name,color=colors[i],size=10)
    totals=[]
    sections=["writer","intent","reader"]
    for i,k in enumerate(arms):
        y=i+(.5 if i>=5 else 0.)
        value=scores[k]["exact_memory"]
        color=f.GREEN if k=="v1_evidence" else f.BLUE if "lightmem" in k or k=="covered_60" else "#77948a"
        ax.barh(y,value,.56,color=color)
        ax.text(value+12,y,str(value),va="center",color=color,size=11.5,weight="bold")
        base=0.
        for section,hue in zip(sections,colors,strict=True):
            volume=ledger["logical_600"][k][section]["total_tokens"]/1000.
            tc.barh(y,volume,.56,left=base,color=hue)
            base+=volume
        totals.append(base)
    peak=max(totals)
    where=[i+(.5 if i>=5 else 0.) for i in range(len(arms))]
    for value,y in zip(totals,where,strict=True):
        tc.text(value+peak*.025,y,f"{value:,.0f}",va="center",size=10.5)
    ax.set_yticks(where,labels)
    tc.set_yticks([])
    ax.set_xticks([0,150,300,450,600])
    f.trim(ax,0,683)
    f.trim(tc,0,peak*1.24)
    for panel in [ax,tc]:
        panel.set_ylim(8.09,-.59)
        panel.axhline(4.75,color="#a9bbb3",linestyle=(0,(3,4)),lw=1.)
    fig.text(.048,.125,"上五行最多 12 条、1,536 个证据 token。下三行放宽证据预算。各行计入共用的意图识别，不能相加当作实际总用量。",size=10.4,color=f.SUB)
    f.note(fig,"LightMem 使用固定上游版本适配项目日记。补齐分段是独立敏感性检查。图中不含向量编码和压缩开销，读取器成绩与 V1 原生计划分开报告。")
    f.export(fig,"lightmem")


def head_to_head():
    """Direct matched-budget comparison. Show counts and the two possible discordant outcomes."""
    from .comparison import KINDS
    summary=read(RUN/"matched/comparison.json")
    report=read(RUN/"matched/report.json")
    methods=("v1_evidence","lightmem","lightmem_covered")
    colors=(f.GREEN,f.BLUE,"#a66a38")
    titles=("V1 证据","LightMem 原分段","LightMem 补齐分段")
    all_scores={r["method"]:r for r in summary["summary"]}
    fig=f.frame("V1     /     LIGHTMEM","同一读取器下，哪种记忆更能帮用户接续任务？",
        "600 条请求  ·  同一 Qwen3.5-4B BF16 读取器  ·  每题最多 12 条证据，1,536 个证据 token",height=8.6)
    for i,(arm,title,color) in enumerate(zip(methods,titles,colors,strict=True)):
        z=all_scores[arm]
        x=.048+i*.309
        fig.text(x,.73,title,color=color,weight="bold",size=13)
        fig.text(x,.65,f"{z['memory_percent']:.2f}%",weight="bold",size=25,color=color)
        fig.text(x+.137,.655,f"{z['memory_hits']} / 600",color=f.SUB,size=12)
        fig.text(x,.597,f"平均证据 {z['mean_evidence_tokens']:,.0f} tokens",size=10.5,color=f.SUB)
        fig.text(x,.556,f"4B 总用量 {z['total_tokens']/10000:,.1f} 万 tokens",size=10.5,color=f.SUB)
    fig.add_artist(f.plt.Line2D([.048,.952],[.524,.524],color=f.LINE,lw=1,transform=fig.transFigure))
    fig.text(.048,.467,"各类答对题数",size=13,weight="bold")
    fig.text(.193,.467,"每类 100 题",size=11,color=f.SUB)
    for i,(title,color) in enumerate(zip(titles,colors,strict=True)):
        fig.text(.45+i*.164,.468,"■  "+title,color=color,weight="bold",size=10.3)
    ax=fig.add_axes([.078,.199,.87,.22])
    xs=np.arange(len(KINDS))
    for j,(arm,color) in enumerate(zip(methods,colors,strict=True)):
        values=[all_scores[arm][kind] for kind in KINDS]
        centers=xs+.22*(j-1)
        ax.bar(centers,values,.193,color=color)
        for x,n in zip(centers,values,strict=True):
            ax.text(x,n+2,str(n),ha="center",va="bottom",weight="bold",size=10,color=color)
    ax.set_xticks(xs,list(KINDS.values()))
    ax.set_yticks([0,50,100])
    ax.set_xlim(-.52,len(KINDS)-.48)
    ax.set_ylim(0,116)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True,color=f.LINE,lw=.7)
    ax.tick_params(axis="x",pad=6)
    key=report["effects"]["v1_evidence-lightmem"]["exact_memory"]
    lo,hi=key["bounds975"]
    fig.text(.048,.115,f"V1 相对原分段 {key['mean']:+.2f} 个百分点，配对 97.5% 区间 [{lo:+.2f}, {hi:+.2f}]。"
            f"仅 V1 答对 {key['wins']} 题，仅原分段答对 {key['losses']} 题。",size=10.6,color=f.INK)
    f.note(fig,"受控模拟任务。V1 用结构化事件，LightMem 从日记抽取记忆。总用量含 4B 写入、意图和读取，编码与压缩另计。原生计划单独评分。")
    f.export(fig,"v1-vs-lightmem")


if __name__=="__main__":
    draw()
    head_to_head()
