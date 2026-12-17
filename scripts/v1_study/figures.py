"""Scientific figures drawn entirely from checked raw scores; no invented data points."""
from pathlib import Path
import os
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle, FancyBboxPatch
from .common import ROOT, RUN, read, now, sha, files, receipt

OUT=ROOT/"output/v1/figures"
INK="#143c34"
GREEN="#14785f"
BLUE="#496b97"
RUST="#b55b2e"
SUB="#536b64"
LINE="#d6e2dc"
BG="#fafbf7"
PALE="#e3f1e9"

def setup():
    OUT.mkdir(exist_ok=True,parents=True)
    supplied=os.getenv("AGENTOS_CJK_FONT")
    font=Path(supplied or "C:/Windows/Fonts/msyh.ttc")
    if not font.is_file():
        raise RuntimeError("Set AGENTOS_CJK_FONT to a Chinese typeface")
    font_manager.fontManager.addfont(str(font))
    bold=font.with_name("msyhbd.ttc")
    if bold.is_file():
        font_manager.fontManager.addfont(str(bold))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(font)).get_name(),
       "figure.facecolor":BG,"axes.facecolor":BG,"savefig.facecolor":BG,"font.size":11,
       "axes.unicode_minus":False,"text.color":INK,"axes.labelcolor":SUB,"xtick.color":SUB,
       "ytick.color":SUB,"axes.spines.top":False,"axes.spines.right":False,
       "axes.spines.left":False,"axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,
       "svg.fonttype":"path","svg.hashsalt":"agentos-v1"})


def frame(num,title,subtitle,*,height=7.7):
    fig=plt.figure(figsize=(13.8,height))
    fig.text(.048,.933,f"AGENTOS   /   DYNAMIC MEMORY      {num}",size=10,color=GREEN,weight="bold")
    fig.text(.048,.865,title,size=21,weight="bold")
    fig.text(.048,.813,subtitle,size=12,color=SUB)
    return fig


def note(fig,txt):
    fig.add_artist(plt.Line2D([.048,.952],[.098,.098],color=LINE,lw=1,transform=fig.transFigure))
    fig.text(.048,.045,txt,size=10.2,color=SUB)


def export(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=145,metadata={"Software":"AgentOS memory V1"})
    fig.savefig(OUT/(name+".svg"),metadata={"Date":None,"Creator":"AgentOS memory V1"})
    plt.close(fig)


def trim(ax,lo,hi):
    ax.set_xlim(lo,hi)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True,color=LINE,lw=.7)
    ax.tick_params(axis="x",pad=6,labelsize=10)


def controlled():
    report=read(RUN/"independent/native/summary.json")
    scores=report["panels"]
    total=scores["all"]["methods"]
    fig=frame("01","两种策略总分接近，错误和追问的分布不同",
        "同一批 600 条请求，按整份计划严格判定。每类 100 条，同一项目的两种历史使用相同的当前请求。")
    a=fig.add_axes([.151,.197,.354,.508])
    areas={"weak":"弱线索接续","switch":"同页换标签","drift":"习惯切换","scope":"偏好与期限","path":"三项材料联用","uncertain":"需要追问"}
    fig.text(.048,.75,"各类计划正确数",size=13,weight="bold")
    for k,(name,label) in enumerate([("v1","动态关联 V1"),("decay","局部衰减")]):
        fig.text(.259+k*.138,.75,"●  "+label,size=10.5,color=(GREEN,BLUE)[k],weight="bold")
    for i,topic in enumerate(areas):
        row=scores["kind/"+topic]["methods"]
        for j,arm in enumerate(("v1","decay")):
            n=row[arm]["correct"]
            y=i-.16+j*.32
            color=(GREEN,BLUE)[j]
            a.barh(y,n,height=.235,color=color,zorder=2)
            a.text(n+1.35,y,str(n),va="center",size=10,color=color,weight="bold")
    a.set_yticks(np.arange(len(areas)),list(areas.values()))
    a.set_ylim(5.5,-.5)
    a.set_xticks([0,25,50,75,100])
    trim(a,0,111)
    fig.text(.555,.75,"整体结果",size=13,weight="bold")
    table=[("整份计划正确","correct"),("作出错误判断","wrong"),("不必要的追问","extra")]
    x=(.555,.805,.932)
    for j,title in enumerate(["600 条请求","V1","衰减"]):
        fig.text(x[j],.671,title,size=11,ha="right" if j else "left",color=SUB)
    for i,(label,key) in enumerate(table):
        y=.586-i*.095
        fig.add_artist(plt.Line2D([x[0],.94],[y+.052,y+.052],color=LINE,lw=.85,transform=fig.transFigure))
        fig.text(x[0],y,label,size=12)
        for j,arm in enumerate(("v1","decay")):
            fig.text(x[j+1],y,str(total[arm][key]),size=14,weight="bold",color=(GREEN,BLUE)[j],ha="right")
    diff=report["effect"]["decay"]["accuracy"]
    lo,hi=diff["bounds975"]
    fig.text(x[0],.285,f"正确率差 {diff['mean']:+.2f} 个百分点",size=14,weight="bold")
    fig.text(x[0],.218,f"97.5% 区间 [{lo:+.2f}, {hi:+.2f}]，包含零。",size=11.5,color=SUB)
    note(fig,"以 50 个项目为单位做 10,000 次配对重采样。需要追问时，正确追问计为正确。此处比较状态解析后的计划，与下游读者选项分开统计。")
    export(fig,"plans")


def traces():
    report=read(RUN/"behavior/report.json")["methods"]
    fig=frame("02","同一天的重复操作，与连续多天的新习惯",
        "两个任务、同一页面和标签。先连续采纳旧任务，再从某一天起改选新任务。所有查询只读已经发生的记录。")
    ax=fig.add_axes([.128,.213,.45,.458])
    fig.text(.048,.737,"旧习惯已持续 8 天",size=13,weight="bold")
    fig.text(.048,.686,"改选首日连续采纳 32 次，之后每天采纳一次",color=SUB)
    names={"v1":"动态关联 V1","decay":"局部衰减","count":"累计次数","no_daily_cap":"去掉日上限","latest":"最近一次"}
    colors={"new":GREEN,"old":"#d3dfeb","ask":"#efba86"}
    for i,arm in enumerate(names):
        for j,entry in enumerate(report[arm]["8"]["by_first_day"]["32"]["trace"]):
            square=FancyBboxPatch((j-.43,i-.29),.86,.58,boxstyle="round,pad=0.02,rounding_size=0.09",
                            facecolor=colors[entry],edgecolor="none")
            ax.add_patch(square)
    ax.set(xlim=(-.56,10.56),ylim=(4.54,-.54))
    ax.set_yticks(np.arange(len(names)),list(names.values()))
    ax.set_xticks(np.arange(11),["原来",*map(str,range(1,11))])
    ax.tick_params(axis="both",labelsize=10)
    ax.set_xlabel("出现新选择的独立天数",labelpad=6)
    for i,(name,key) in enumerate([("旧任务","old"),("新任务","new"),("追问","ask")]):
        fig.text(.32+i*.085,.738,"■",color=colors[key],size=15,va="center")
        fig.text(.337+i*.085,.738,name,size=10,va="center")
    fig.text(.634,.737,"多久稳定转向新任务？",size=13,weight="bold")
    fig.text(.634,.686,"首日起每天只采纳一次，单位为天",color=SUB)
    for i,(col,label) in enumerate([("days","原习惯"),("v1","V1"),("decay","衰减"),("count","计数")]):
        x=.641+i*.092
        fig.text(x,.596,label,size=11,color=SUB)
        for j,days in enumerate(["2","4","8","16","32"]):
            v=days+" 天" if col=="days" else report[col][days]["by_first_day"]["1"]["stable_new"]
            fig.text(x,.52-.078*j,str(v or ">10"),size=12,weight="bold" if col=="v1" else "normal",
                     color=GREEN if col=="v1" else INK)
    note(fig,"机制诊断，不计入准确率。首日 1、12、32 次均做测试，并互换任务身份。稳定转向指此后至第 10 天均选新任务。没有新观察时，普通习惯不会自动改变。")
    export(fig,"adaptation")


def public():
    data=read(RUN/"public/results.json")["results"]
    fig=frame("03","真实代码仓库中，共同修改的历史能帮助找回相关文件",
        "24 个新仓库，冻结参数。给定一个文件，在前三个建议中至少找到一个本次同时改动的已知文件，先逐仓库计分再取平均。",height=9)
    for i,(mode,left,right,title) in enumerate([("seen","occurrences","binary","已出现的文件  ·  增加共改次数"),
                                               ("new","transfer","static","首次出现的文件  ·  引入相似文件的历史")]):
        block=data[mode]
        s=block["panels"]["eligible"]["metrics"]["hit3"]
        diff=s["differences"][left+"-"+right]
        lo,hi=diff["interval975"]
        x=.048+.47*i
        fig.text(x,.743,title,size=13,weight="bold")
        fig.text(x,.675,f"{s['scores'][right]['macro']:.2f}%  →  {s['scores'][left]['macro']:.2f}%",
               size=19,color=GREEN,weight="bold")
        fig.text(x,.621,f"差值 {diff['gain']:+.2f} 个百分点    97.5% 区间 [{lo:+.2f}, {hi:+.2f}]",size=10.8,color=SUB)
        values=sorted((100*(r["hits"][left]-r["hits"][right])/r["n"],k) for k,r in block["projects"].items())
        assert len(values)==24
        ax=fig.add_axes([x,.239,.423,.341])
        ax.axhline(0,color=INK,zorder=1,linewidth=.9)
        for j,(v,_) in enumerate(values):
            ax.bar(j,v,.77,color=(GREEN if v>=0 else RUST))
        ax.set_xlim(-.7,len(values)-.3)
        ax.set_xticks([])
        ax.tick_params(axis="y",labelsize=9)
        ax.yaxis.grid(True,color=LINE,lw=.75)
        ax.set_axisbelow(True)
        ax.set_ylim(min(-4,min(v for v,_ in values)-1.5),max(v for v,_ in values)*1.14)
        fig.text(x,.169,f"{block['eligible']:,} 个可评估位置   ·   {diff['positive']}/24 个仓库提升   ·   每根柱代表一个仓库",size=10.8)
    note(fig,"柱高表示 Hit@3 的百分点变化，两幅图分别排序、纵轴尺度不同。按仓库做配对重采样。共同修改是协作行为的代理信号，不能直接衡量对话意图。")
    export(fig,"public")


def run():
    setup()
    controlled()
    traces()
    public()


if __name__=="__main__":
    run()
