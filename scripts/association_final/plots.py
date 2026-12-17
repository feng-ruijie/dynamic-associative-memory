"""Publication-size 16:9 statistical figures derived only from stored observations."""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
from .trial import WORK,PUBLIC,read

INK="#142f2c"
GRAY="#506963"
GREEN="#016c57"
TERRACOTTA="#b54b22"
BLUE="#385d92"
GRID="#dbe6e1"
PAPER="#fcfdf9"


def setup():
    PUBLIC.mkdir(exist_ok=True,parents=True)
    family=Path(os.getenv("AGENTOS_CJK_FONT","C:/Windows/Fonts/msyh.ttc"))
    font_manager.fontManager.addfont(str(family))
    other=family.with_name("msyhbd.ttc")
    if other.exists():
        font_manager.fontManager.addfont(str(other))
    plt.rcParams.update({"svg.fonttype":"path","svg.hashsalt":"association-20261217",
        "font.family":font_manager.FontProperties(fname=str(family)).get_name(),
        "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
        "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,
        "font.size":14,"text.color":INK,"axes.labelcolor":GRAY,"xtick.color":GRAY,
        "ytick.color":GRAY,"figure.facecolor":PAPER,"axes.facecolor":PAPER})


def baseline(fig,y):
    fig.add_artist(plt.Line2D([.05,.95],[y,y],transform=fig.transFigure,lw=1,color=GRID))


def open_fig(num,title,sub):
    fig=plt.figure(figsize=(16,9))
    fig.text(.05,.928,f"AGENTOS    /    动态关联专项实验     {num}",fontsize=13,color=GREEN,weight="bold")
    fig.text(.05,.845,title,size=26,weight="bold")
    fig.text(.05,.78,sub,size=15,color=GRAY)
    baseline(fig,.736)
    return fig


def axis(ax,ticks,max_y,interval,percent=False):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=1)
    ax.set_ylim(0,max_y)
    ax.set_yticks([v*interval for v in range(round(max_y/interval)+1)])
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xticks(ticks)
    ax.tick_params(pad=9,labelsize=13)


def line(ax,x,y,c,style="-",width=3.4,dot="o"):
    ax.plot(x,y,color=c,lw=width,linestyle=style,marker=dot,markersize=6.8,
            markeredgecolor=PAPER,markeredgewidth=1.2,zorder=4)


def finish(fig,name,note):
    baseline(fig,.104)
    fig.text(.05,.045,note,size=12,color=GRAY)
    fig.savefig(PUBLIC/(name+".png"),dpi=150,metadata={"Software":"AgentOS"})
    fig.savefig(PUBLIC/(name+".svg"),metadata={"Date":None,"Creator":"AgentOS"})
    plt.close(fig)


def draw_dose(summary):
    data=[z for z in summary["dose"] if z["layer"]=="all"]
    assert [z["k"] for z in data]==list(range(11))
    x=list(range(11))
    fig=open_fig("01","两条记忆各出现 10 次，一起用几次才有帮助？",
      "固定记忆内容和查询，分别强化目标搭档或另一个搭档。每个点测 600 个配对，记录原目标进入前三的比例。")
    ax=fig.add_axes([.107,.237,.665,.397])
    axis(ax,x,60,10,True)
    ax.set_xlim(-.1,10.15)
    ax.set_xlabel("线索与指定搭档共同使用的次数",labelpad=13)
    fig.text(.05,.671,"目标进入前三的比例",size=16,weight="bold")
    for k,label,color,style,marker in [
        ("static_pct","静态检索",BLUE,"--",None),
        ("opposite_pct","强化另一搭档",TERRACOTTA,"-","s"),
        ("dynamic_pct","强化目标搭档",GREEN,"-","o")]:
        y=[v[k] for v in data]
        line(ax,x,y,color,style,3.1 if k!="dynamic_pct" else 4.0,marker)
        yf=.237+.397*y[-1]/60.
        fig.text(.798,yf+.013,label,color=color,fontsize=14,weight="bold",va="bottom")
        fig.text(.798,yf-.005,f"{y[-1]:.2f}%",fontsize=21,color=color,weight="bold",va="top")
        if k=="dynamic_pct":
            for j in (1,3,5):
                ax.annotate(f"{y[j]:.2f}%",(j,y[j]),xytext=(0,14),textcoords="offset points",
                            ha="center",weight="bold",color=color,size=14)
    fig.text(.648,.675,"强化目标 10 次后，多命中 223 次",size=15,color=GREEN,weight="bold")
    finish(fig,"01-co-use","受控模拟，50 个项目各 12 个配对。每次查询给出完整起点，起点占用前三中的一位。三组使用相同的文本、向量和检索配置。")


def draw_shift(summary):
    series=summary["switch"]
    x=[z["step"] for z in series]
    fig=open_fig("02","换用新脚本后，旧关联怎样被替代？",
       "先连续 10 次使用旧脚本，随后每天确认一次新脚本。两种机制读取同一段记录，纵轴分别使用各自的计分规则。")
    for i,(title,score,y1,y2,cross,caption) in enumerate([
          ("通用检索的原始边权","边权","old_weight","new_weight",9,"第 9 次，新边权首次超过旧边权"),
          ("V1 指定任务后的脚本选择","支持份额","v1_old_share","v1_new_share",3,"第 3 次，V1 在两个脚本中改选新脚本")]):
        left=.087+i*.472
        ax=fig.add_axes([left,.266,.373,.312])
        axis(ax,[0,3,6,9,12,15],1.,.25)
        ax.set_ylim(-.025,1.025)
        ax.set_xlim(-.15,15.15)
        fig.text(left-.036,.664,title,size=17,weight="bold")
        fig.text(left-.036,.605,score,size=12,color=GRAY)
        ax.axvline(cross,color="#728e85",lw=1.3,ls=(0,(3,4)))
        for key,color,mark in [(y1,TERRACOTTA,"s"),(y2,GREEN,"o")]:
            line(ax,x,[r[key] for r in series],color,"-",3.4,mark)
        fig.text(left+.184,.175,caption,size=14,weight="bold",ha="center",color=GREEN)
    fig.text(.685,.935,"■  旧脚本",color=TERRACOTTA,weight="bold",size=13)
    fig.text(.80,.935,"●  新脚本",color=GREEN,weight="bold",size=13)
    fig.text(.50,.122,"横轴为改用新脚本后的确认次数，0 表示刚用完第 10 次旧脚本",size=12,color=GRAY,ha="center")
    finish(fig,"02-switch","200 个正反配对。左图每步保留 98% 旧权重，右图对历次联用按 0.8 衰减并归一化。份额不代表正确概率，单纯累计次数到第 11 次才严格反超。")


def main():
    setup()
    summary=read(WORK/"results.json")
    draw_dose(summary)
    draw_shift(summary)


if __name__=="__main__":
    main()
