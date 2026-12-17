"use strict";
const $ = (id) => document.getElementById(id);
const model = JSON.parse($("config").textContent);
const offline = !!model.replays;
const sceneText = {
  pair: ["跨周接续","同一句话，能接上哪项工作？","试着交换历史配对。两项任务出现的次数不变，只有它们与当前标签的关系变了。"],
  trial: ["临时试用","短期试用会改变长期习惯吗？","沿时间轴查看试用开始、到期与主动采纳。到期时可以追问，避免替用户做决定。"],
  chain: ["材料联想","只记得任务，还能找齐材料吗？","逐步组合脚本、数据源和配置的联用记录。撤回其中一份材料，观察建议如何变化。"],
  file: ["文件联想","新文件没有搭档，先检查哪里？","切换新旧文件，观察系统如何借用相似文件的历史来推荐配套修改。路径只用于演示。"]
};
const action = {propose:"建议接续",inspect:"先查失败",check:"查看运行",status:"返回进度",clarify:"需要确认"};
const phase = {ok:"上次已完成",running:"正在运行",failed:"上次失败",ready:"待运行"};
const shortPrompts = ["再跑一轮","换模型和并发","查进度","查失败","暂不重跑","指定任务"];
const base = (scene) => ({scene,step:scene==="file"?1:2,reverse:false,tag:0,text:model.prompts[0]});
let q = base("pair"), current = null, serial = 0;
function node(name, cls, text) {
  const n = document.createElement(name);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function btn(text, handler, active) {
  const n = node("button","",text);
  n.type = "button";
  n.addEventListener("click",handler);
  if (active !== undefined) n.setAttribute("aria-pressed", String(active));
  return n;
}
function controls() {
  const file = q.scene==="file", pair = q.scene==="pair";
  const pages = Object.keys(sceneText);
  $("title").textContent = sceneText[q.scene][1];
  $("subtitle").textContent = sceneText[q.scene][2];
  $("num").textContent = "0"+(pages.indexOf(q.scene)+1);
  $("nav").replaceChildren(...pages.map(key => btn(sceneText[key][0],()=>{q=base(key);update();},key===q.scene)));
  $("steps").replaceChildren(...model.checkpoints[q.scene].map((checkpoint,i) =>
    btn(checkpoint[1],()=>{q.step=i;update();},q.step===i)));
  $("tags").replaceChildren();
  $("querytitle").textContent=file?"当前文件":"当前请求";
  if (pair || file) {
    const tags = file ? ["query_async.py","query.py"] : model.contexts.map(v=>"实验台 · "+v);
    tags.forEach((tag,i)=>$("tags").append(btn(tag,()=>{q.tag=i;update();},q.tag===i)));
  } else $("tags").append(node("span","stamp","实验台 / 检索"));
  $("reverse").hidden = !pair;
  $("changed").hidden = !pair;
  $("reverse").setAttribute("aria-pressed",String(q.reverse));
  $("reverse").textContent = q.reverse?"恢复历史配对":"交换历史配对";
  $("changed").textContent = q.reverse?"已交换 · 两项任务总次数不变":"仅改变过去的标签与任务对应关系";
  $("query").replaceChildren();
  $("examples").replaceChildren();
  if (file) {
    $("query").append(node("code","",q.tag?"src/query.py":"src/query_async.py"));
    $("examples").append(node("p","","已有 208 条早期模拟提交，下方统计只使用回放日期之前的记录。"));
  } else {
    const input=node(offline?"select":"input");
    input.id="text"; input.setAttribute("aria-label","用户请求");
    if(offline){
      model.prompts.forEach((t,i)=>input.add(new Option(t,t)));
      input.onchange=()=>{q.text=input.value;update();};
    } else {
      input.type="text";input.maxLength=512;input.placeholder="输入一句接续请求";
    }
    input.value=q.text;
    $("query").append(input);
    if(!offline){
      const go=node("button","","预览");go.type="submit";$("query").append(go);
    }
    const indices = offline ? [0,1,2,3] : [0,1,2,3,4];
    indices.filter(i=>model.prompts[i]!==q.text).forEach(i=>{
      $("examples").append(btn(shortPrompts[i],()=>{q.text=model.prompts[i];update();}));
    });
  }
}
function feed(ids) {
  const selected = new Set(ids), timeline=current.timeline;
  $("count").textContent = timeline.length+" 条";
  $("legend").replaceChildren(node("span","dot","绿色标记为本次引用 · 最近在前"));
  const list=timeline.slice().reverse().map(e=>{
    const hot=selected.has(e.id), item=node("div","item"+(hot?" hot":""));
    item.id="event-"+e.id;
    const stamp=node("span","stamp",e.date+"  /  "+e.id);
    if(hot) stamp.append(node("em","","已引用"));
    item.append(stamp,node("div","label",e.label));
    return item;
  });
  $("feed").replaceChildren(...list);
  $("feed").scrollTop=0;
}
function details(label,content) {
  $("modalTitle").textContent=label;
  $("body").replaceChildren(...content);
  $("modal").showModal();
}
function jump(id) {
  const e=$("event-"+id);
  if(!e){
    details("早期记录", [node("p","",id+" 属于已折叠的 208 条早期模拟提交。")]);return;
  }
  e.scrollIntoView({behavior:"smooth",block:"nearest"});
  e.animate([{background:"#f9c98c"},{background:"#eff8f2"}],{duration:1300});
}
function card(label, title, text, code, ids, ask=false) {
  const el=$("result");
  el.className=ask?"ask":"";
  const cap=node("div","kicker");
  cap.append(node("b","",label),document.createTextNode(" V1  /  预览"));
  el.replaceChildren(cap,node("h2","",title),node("p","",text));
  if(code) el.append(node("code","",code));
  const links=node("div","evidence",ids.length?"相关记录":"仅使用当前输入");
  ids.forEach(id=>links.append(btn(id,()=>jump(id))));
  el.append(links); feed(ids);
}
function row(label, value) {
  const x=node("div","compare");
  x.append(node("span","",label),node("span","", value));
  return x;
}
function ranking(list, note) {
  const target=$("ranking");target.replaceChildren();
  list.forEach(([name,value])=>{
    const item=node("div","ranking"),top=node("div","barlabel");
    top.append(node("span","",name),node("span","",value.toFixed(3)));
    const bar=node("div","bar"), fill=node("div");
    fill.style.width=Math.max(0,Math.min(100,100*value))+"%";
    bar.append(fill);item.append(top,bar);target.append(item);
  });
  target.append(node("p","",note));
}
function outputText(v) {
  const p=v.plan;
  if(p.action==="clarify")return "追问";
  return action[p.action]+" · "+model.tasks[p.task];
}
function plans() {
  const v=current.plans.v1, plan=v.plan, d=v.diagnostics, args=plan.arguments;
  const ask=plan.action==="clarify", title=ask?"先向用户确认":model.tasks[plan.task];
  const path=d.path, chain=q.scene==="chain";
  const reasons={
    window:"当前页面仍在试用期内，临时安排优先于长期习惯。",
    named:"请求直接指定了这项任务。", single:"当前只有这一项有效任务。",
    associated:"当前页面与标签共同指向这项任务，历史采纳分布在 "+(d.independent_days||0)+" 个不同日期。",
    unrepaired_failure:"这项任务上次没有成功。先看错误，等待修复回执后再建议重跑。",
    in_progress:"上一轮仍在运行，先确认进度，避免重复启动。"
  };
  let text=ask?v.question:(reasons[v.reason]||"根据当前有效的任务记录生成建议。");
  if(args && chain)text="历史联用记录支持一条完整的材料路径，已核对各项材料仍然可用。";
  let code="";
  if(args)code=[plan.tool+"  ·  "+args.model+"  ·  "+args.workers+" workers",
    chain?args.script+" → "+args.source+" → "+args.preset:""].filter(Boolean).join("\n");
  if(plan.action==="inspect")code=plan.run_id+"  /  "+plan.error;
  if(plan.action==="status")code=(phase[plan.status]||plan.status)+"  /  "+(plan.run_id||"暂无运行回执");
  const ids=Array.from(new Set([...v.evidence,...v.state]));
  card(action[plan.action],title,text,code,ids,ask);
  $("evidenceTitle").textContent=chain?"材料路径":"候选支持度";
  if(chain && path){
    ranking([],path.chain?.length?path.chain.join(" → "):"当前缺少可连接的有效材料。");
    (path.support||[]).forEach((group,i)=>$("ranking").append(row(["脚本","数据源","配置"][i],group.length+" 条联用记录")));
  }else{
    ranking(v.ranking.map(([id,score])=>[model.tasks[id],score]),
      v.ranking.length?"分值用于候选排序，不能解释为成功概率。":"当前走的是明确指令、唯一候选或追问分支，未产生排序分数。");
  }
  let why="只读预览不会写入采纳记录。连续点击同一天的同一选择只记一次。";
  if(q.scene==="trial")why="只有试用期外的自主选择才能确认新习惯。本次暂缓计入 "+(d.withheld||[]).length+" 条，恢复计入 "+(d.reinstated||[]).length+" 条。";
  if(v.reason==="window")why="从发出当天起计算三个本地日，期内的采纳会暂时隔离。";
  if(chain)why="沿任务 → 脚本 → 数据源 → 配置逐层找证据。关键材料被撤回或备选证据不足时先追问。";
  if(d.matches!==undefined && q.scene==="pair")why="标签“"+current.tag+"”在实验台有 "+d.matches+" 条有效采纳，横跨 "+d.independent_days+" 天。一次性的选择不改变长期偏好。";
  $("basis").replaceChildren(node("h3","","怎样使用记忆"),node("p","",why));
  const keys=chain?["no_link","decay","v1"]:["latest","count","decay","v1"];
  const names={latest:"最近一次",count:"局部计数",decay:"局部衰减",v1:"动态关联",no_link:"去掉联用"};
  const table=$("methods");
  table.replaceChildren(node("h3","","同一段历史下的对照"));
  keys.forEach(k=>{
    const method=current.plans[k];
    const txt=chain&&method.plan.arguments?method.plan.arguments.source+" · "+method.plan.arguments.preset:outputText(method);
    table.append(row(names[k],txt));
  });
  table.append(node("p","comparisonNote","各方法共用任务状态与请求解析。模拟回放仅说明行为，不计入基准成绩。"));
}
function files() {
  const f=current.files, items=f.suggestions, best=items[0];
  const ids=best?[...best.direct_uses,...best.nearby_uses.map(x=>x[1])]:[];
  const seen=f.method==="seen";
  card("建议检查", best?best.item:"暂无线索",
    seen?"这个文件出现过。系统会综合直接合改、相似文件与路径特征，推荐需要一起检查的文件。":
         "这个文件还没有改动记录。系统借用相似路径和相关文件的合改历史推断候选。",
    current.seed+"  →  "+(best?best.item:"?"),Array.from(new Set(ids)),!best);
  $("evidenceTitle").textContent="候选文件";
  ranking(items.map(i=>[i.item,i.score]),"按关联得分排列，得分不是置信概率。");
  $("basis").replaceChildren(node("h3","","如何联想"),row("已知候选",f.candidates),
    row("已出现过",seen?"是":"否"),row("直接合改例子",best?.direct_uses.length||0),row("相似路径例子",best?.nearby_uses.length||0));
  $("methods").replaceChildren(node("h3","","历史见证"),node("p","",best?.nearby_uses.map(x=>x.join(" · ")).join(" / ")||"没有相似路径的历史见证。"),
    node("p","comparisonNote","每类最多列三条历史例子。推荐只展示路径，不会打开或改写文件。"));
}
async function update(){
  const ticket=++serial;
  const active=document.activeElement;
  const prior=active?.parentElement?.id;
  const index=prior?Array.from(active.parentElement.children).indexOf(active):-1;
  controls();
  if(active&&!active.isConnected&&prior)$(prior)?.children[index]?.focus({preventScroll:true});
  $("error").hidden=true;
  try {
    let value;
    if(offline){
      value=model.replays[[q.scene,q.step,+q.reverse,q.tag,model.prompts.indexOf(q.text)].join("/")];
    }else{
      const response=await fetch("/replay",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(q)});
      if(!response.ok)throw new Error("input");
      value=await response.json();
    }
    if(ticket!==serial)return;
    current=value;$("date").textContent=value.date;
    if(q.scene==="file")files();else plans();
    $("inspect").disabled=false;
  }catch(err){
    if(ticket!==serial)return;
    $("inspect").disabled=true;
    ["feed","ranking","basis","methods","result","count","date"].forEach(id=>$(id).replaceChildren());
    $("error").hidden=false;
    $("error").textContent="未能生成预览。请检查本地服务或输入后再试。";
  }
}
$("mode").textContent=offline?"离线回放":"本地实时预览";
$("form").onsubmit=e=>{e.preventDefault();if($("text")){q.text=$("text").value;update();}};
$("reset").onclick=()=>{q=base(q.scene);update();};
$("reverse").onclick=()=>{q.reverse=!q.reverse;update();};
$("inspect").onclick=()=>details("本次输入与完整结果",[node("pre","",JSON.stringify({request:q,result:current},null,2))]);
$("help").onclick=()=>details("如何读这次回放",[
  node("p","","先选场景和日期，再切换标签或请求。历史中绿色的条目是当前建议引用的证据，点击回执编号可以定位原始记录。"),
  node("p","","在“跨周接续”里，交换历史配对会同步改变另一种标签的对应任务。系统能否识别变化，取决于已有的跨日采纳证据和任务状态。"),
  node("p","","“临时试用”展示到期后的追问与重新确认。“材料联想”测试多步路径。“文件联想”展示已有文件和新路径怎样找到候选。"),
  node("p","",offline?"此文件包含由真实本地引擎逐一算出的有限场景。运行 python -m agentos_memory demo --open 可输入自己的接续请求。":"每次请求都用演示记录重建独立的内存数据库。支持常用中文和英文短句，可试试“先别重跑，只看进度”。"),
  node("p","","这套演示使用本地规则和词项匹配，无需联网。研究评测另用冻结的 4B 模型与向量编码器。所有结果仅供核对，没有启动任务或修改文件的权限。")
]);
update();
