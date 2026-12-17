// From the repository root: node scripts/v1_study/check_ui.cjs http://127.0.0.1:PORT/
const fs = require("fs"), path = require("path"), assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const {chromium}=require(path.resolve(".local/v1-ui-check/node_modules/playwright-core"));
const dest="runs/agent-memory-v1-20261215/interface";
fs.mkdirSync(dest,{recursive:true});
const chrome=process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
(async()=>{
  const t=Date.now(), browser=await chromium.launch({executablePath:chrome, headless:true});
  const stats={version:browser.version(),views:[],errors:[],observed:0};
  try {
    const offline=pathToFileURL(path.resolve("output/v1/agent-memory.html")).href;
    for (const width of [1360,390,825,1080]) {
      const url=width===825?process.argv[2]:offline;
      assert(url);
      const page=await browser.newPage({viewport:{width,height:width===390?844:890},locale:"zh-CN"});
      page.on("pageerror", e=>stats.errors.push(String(e)));
      page.on("console",m=>{ if (m.type()==="error")stats.errors.push(m.text()); });
      page.on("request",r=>{ if (!r.url().startsWith(url) && !r.url().startsWith("data:"))stats.errors.push("Unexpected connection"); });
      await page.goto(url);
      const expect=async s=>{
        await page.locator("#result").filter({hasText:s}).waitFor({timeout:4500});
        assert.equal(await page.locator("#error").isVisible(),false);
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
        stats.observed++;
      };
      const click=async sel=>{await page.locator(sel).click({timeout:4500});};
      const shot=async key=>{await page.screenshot({path:dest+"/"+key+"-"+width+".png",fullPage:true});};
      await expect("动态记忆评测");
      await shot("overview");
      await click("#reverse"); await expect("先查失败");
      await click("#tags button:last-child"); await expect("动态记忆评测");
      await click("#reset"); await expect("动态记忆评测");
      await click("#steps button:first-child"); await expect("需要确认");
      await click("#steps button:last-child"); await expect("动态记忆评测");
      if(url===offline){
        await page.selectOption("#text",{label:"再跑一次，这次换成 9B，并发 4"}); await expect("9B");
        await page.selectOption("#text",{label:"先别重跑"}); await expect("需要确认");
      }else{
        await page.fill("#text","先别重跑，只看进度");await click("#query button");await expect("返回进度");
        await page.fill("#text","再跑一次，这次用 9B，4 个并发");await click("#query button");await expect("9B");
      }
      await click("#nav button:nth-child(2)");await expect("试用期已经结束");
      await click("#steps button:nth-child(2)");await expect("检索训练");
      await click("#steps button:last-child");await expect("当前页面与标签");
      await click("#nav button:nth-child(3)");await expect("memory.jsonl");
      await click("#steps button:last-child");await expect("需要确认");
      await click("#nav button:nth-child(4)");await expect("tests/test_query.py");
      await click("#tags button:last-child");await expect("这个文件出现过");
      await click("#inspect");assert(await page.locator("dialog pre").isVisible());
      await page.keyboard.press("Escape");
      await click("#help");assert(await page.locator("dialog").isVisible());
      await page.keyboard.press("Escape");
      stats.views.push({width,mode:url===offline?"offline":"live"});
      await page.close();
    }
    assert.deepEqual(stats.errors,[]);
  } finally {
    await browser.close();
    stats.seconds=(Date.now()-t)/1000;
    stats.done=new Date().toISOString();
    fs.writeFileSync(dest+"/browser.json",JSON.stringify(stats)+"\n");
    console.log(stats);
  }
})().catch(e=>{console.error(e);process.exitCode=1});
