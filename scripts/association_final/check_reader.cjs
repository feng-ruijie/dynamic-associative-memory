const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {chromium}=require(path.resolve(".local/v1-ui-check/node_modules/playwright-core"));
const {pathToFileURL}=require("node:url");
const dir="runs/association-final-20261217/";
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe"});
 const result={browser:browser.version(),widths:[],errors:[],start:new Date().toISOString()};
 try{
  for(const width of [1360,390]){
   const page=await browser.newPage({viewport:{width,height:850},deviceScaleFactor:1});
   page.on("pageerror",e=>result.errors.push(String(e)));
   page.on("request",r=>{if(!/^(data:|file:)/.test(r.url()))result.errors.push("Unexpected network request");});
   page.setDefaultTimeout(4000);
   await page.goto(pathToFileURL(path.resolve("output/association-final/index.html")).href);
   assert.equal(await page.locator("#body tr").count(),115);
   assert.equal(await page.locator("main h2[id]").count(),9);
   assert(await page.evaluate(()=>[...document.images].length===2&&[...document.images].every(i=>i.naturalWidth===2400)));
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
   await page.screenshot({path:dir+"report-"+width+".png"});
   await page.selectOption("#level","不报分");
   assert.equal(await page.locator("#body tr:visible").count(),10);
   await page.fill("#search","R67");
   assert.equal(await page.locator("#body tr:visible").count(),1);
   await page.fill("#search","");
   await page.selectOption("#level","专题");
   assert.equal(await page.locator("#body tr:visible").count(),10);
   await page.selectOption("#level","");
   await page.fill("#search","LightMem");
   assert(await page.locator("#body tr:visible").count()>3);
   result.widths.push(width);await page.close();
  }
  assert.deepEqual(result.errors,[]);
 }finally{await browser.close()}
 result.done=new Date().toISOString();
 fs.writeFileSync(dir+"web-check.json",JSON.stringify(result)+"\n");console.log(result);
})().catch(err=>{console.error(err);process.exitCode=1;});
