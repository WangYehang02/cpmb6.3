// Offline unit test of the generated report functions. No browser or network.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const html = fs.readFileSync("results/index.html", "utf8");
const source = html.split("<script>")[1].split("</script>")[0];
const ids = new Map([...html.matchAll(/ id="([^"]+)"/g)].map(match=>[match[1],{
    addEventListener(){}, showModal(){this.open=true}, close(){this.open=false}
}]));
let handler;
const mock = {
  getElementById: id=>ids.get(id),
  querySelectorAll: ()=>[],
  addEventListener(key,callback){ if(key==="click")handler=callback; }
};
vm.runInNewContext(source,{document:mock},{timeout:5000});
function press(dataset){handler({target:{closest(){return {dataset}}}})}
for(const run of ["replay","refit"])for(const metric of ["auroc","ap"])for(const view of ["baseline","all"]){
    press({run});press({metric});press({view});
    const get=id=>ids.get(id).innerHTML;
    assert.equal((get("matrix").match(/data-graph=/g)||[]).length,16*(view==="baseline"?13:33));
    assert.equal((get("ablationGrid").match(/data-graph=/g)||[]).length,16*11);
    assert.equal(ids.get("matchedBlock").hidden,run!=="refit");
    assert.ok(get("matchedResults").includes("质心加同一残差修正"));
    assert.ok(!/undefined|NaN/.test(get("overview")+get("matrix")+get("summary")));
    for(let graph=0;graph<16;graph++){
        press({id:"3",graph:String(graph),diff:"1"});
        assert.equal(ids.get("popup").open,true);
        assert.equal((get("seedTable").match(/<tr>/g)||[]).length,6);
        assert.deepEqual([...get("seedTable").matchAll(/<th scope="row">(\d+)<\/th>/g)].map(m=>+m[1]),[0,1,2,3,42]);
    }
}
console.log("Passed 8 report states and 128 simulated detail views.");
