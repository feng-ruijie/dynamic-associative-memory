// Offline artifact QA against the archived paired counts, with no external site access.
const fs=require("node:fs"), path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const {chromium}=require(path.resolve(".local/v1-ui-check/node_modules/playwright-core"));
const root="runs/agent-memory-v1-20261215";
const analysis=JSON.parse(fs.readFileSync(root+"/matched/comparison.json","utf8"));
const html=pathToFileURL(path.resolve("output/v1/comparison.html")).href;
const chrome=process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:chrome});
  const qa={started:new Date().toISOString(),browser:browser.version(),screens:[],selections:0,errors:[]};
  try{
    for(const width of [1360,390,800]){
      const page=await browser.newPage({viewport:{width,height:880},locale:"zh-CN"});
      page.setDefaultTimeout(6000);
      page.on("pageerror",e=>qa.errors.push(String(e)));
      page.on("request",r=>{if(!r.url().startsWith("file:")&&!r.url().startsWith("data:"))qa.errors.push("unexpected network");});
      await page.goto(html);
      const value=async sel=>(await page.locator(sel).textContent()).trim();
      const ok=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      const count=async n=>{assert.equal(Number((await value("#pos")).split("/").at(-1)),n);qa.selections++;};
      await count(600);await ok();
      assert.equal(await value("#ln"),analysis.summary[0].memory_hits+" / 600");
      await page.screenshot({path:root+"/interface/comparison-"+width+".png",fullPage:true});
      for(const row of analysis.summary.slice(1)){
        await page.selectOption("#arm",row.method);
        assert.equal(await value("#rn"),row.memory_hits+" / 600");
        await ok();
        const total=analysis.paired.all[row.method];
        for(const [code,key] of [["1","v1_only"],["2","other_only"],["0","both"],["3","neither"]]){
          await page.selectOption("#outcome",code);
          await count(total[key]);
        }
        await page.click("#reset");
      }
      await page.selectOption("#arm","lightmem");
      await page.click('button[data-kind="drift"]');
      await count(100);
      const first=await value("#qid"),query=await value("#question");
      await page.click("#pair");
      assert.notEqual(await value("#qid"),first);
      assert.equal(await value("#question"),query);
      await page.click("#reset");
      await page.selectOption("#lang","zh");await count(300);await ok();
      await page.click("#reset");
      await page.selectOption("#miss","yes");await count(228);
      await page.fill("#search","nonexistent_xyz");await count(0);
      await page.click("#reset");await count(600);
      await page.click("#next");await page.click("#prev");
      await page.locator(".evidence details summary").first().click();
      assert(await page.locator(".raw").first().isVisible());
      await ok();
      qa.screens.push(width);
      await page.close();
    }
    assert.deepEqual(qa.errors,[]);
  }finally{
    await browser.close();
    qa.done=new Date().toISOString();
    console.log(qa);
  }
  fs.writeFileSync(root+"/interface/comparison-browser.json",JSON.stringify(qa)+"\n");
})().catch(e=>{console.error(e);process.exitCode=1;});
