// Cracken 1.0 — actual browser training + inference engine (TensorFlow.js)
(() => {
  const state = { texts: [], net: null, tok: null, busy: false, stop: false, optimizer: null, lastLoss: null, samples: 0 };
  const clean = s => String(s || "").replace(/\s+/g, " ").trim();
  function extract(o) {
    return [o.title, o.category, o.focus, o.content, o.explanation, o.example_code, o.practice, o.best_practice, o.example]
      .filter(Boolean).join("\n");
  }
  function parseJSONL(raw) {
    const out=[];
    for (const line of raw.split(/\r?\n/)) {
      if (!line.trim()) continue;
      try { const o=JSON.parse(line); const t=clean(extract(o) || JSON.stringify(o)); if(t.length>12) out.push(t); }
      catch { const t=clean(line); if(t.length>12) out.push(t); }
    }
    return out;
  }
  function tokenizer(corpus, maxV=768) {
    const freq=new Map();
    for(const ch of corpus) freq.set(ch,(freq.get(ch)||0)+1);
    const chars=[...freq].sort((a,b)=>b[1]-a[1]).slice(0,maxV-2).map(x=>x[0]);
    const vocab=["<PAD>","<UNK>",...chars], map=new Map(vocab.map((c,i)=>[c,i]));
    return {vocab, encode:s=>[...s].map(c=>map.get(c)??1), decode:ids=>ids.map(i=>vocab[i]||"").filter(c=>c!=="<PAD>"&&c!=="<UNK>").join("")};
  }
  function initNet(V,T,D) {
    const rand=(shape,scale)=>tf.variable(tf.randomNormal(shape,0,scale));
    return {T,D,V,E:rand([V,D],.08),P:rand([T,D],.08),Wq:rand([D,D],.08),Wk:rand([D,D],.08),Wv:rand([D,D],.08),Wo:rand([D,D],.08),W1:rand([D,D*2],.06),b1:tf.variable(tf.zeros([D*2])),W2:rand([D*2,D],.06),b2:tf.variable(tf.zeros([D])),Wout:rand([D,V],.06),bout:tf.variable(tf.zeros([V]))};
  }
  function variables(n){return Object.values(n).filter(x=>x instanceof tf.Variable);}
  function parameterCount(n){return variables(n).reduce((s,x)=>s+x.size,0);}
  function forward(n,ids) {
    return tf.tidy(()=>{
      const x=tf.gather(n.E,ids).add(n.P.expandDims(0));
      const q=x.matMul(n.Wq),k=x.matMul(n.Wk),v=x.matMul(n.Wv);
      let scores=q.matMul(k,false,true).div(Math.sqrt(n.D));
      const mask=tf.linalg.bandPart(tf.ones([n.T,n.T]),-1,0);
      scores=scores.add(tf.scalar(1).sub(mask).mul(-1e9));
      const att=tf.softmax(scores,-1);
      const h=x.add(att.matMul(v).matMul(n.Wo));
      const ff=tf.relu(h.matMul(n.W1).add(n.b1)).matMul(n.W2).add(n.b2);
      return h.add(ff).matMul(n.Wout).add(n.bout);
    });
  }
  function samples(tokenizer,T,limit) {
    const xs=[],ys=[];
    for(const text of state.texts) {
      const ids=tokenizer.encode(text);
      for(let p=0;p+T<ids.length;p+=Math.max(1,Math.floor(T/2))) {
        xs.push(ids.slice(p,p+T)); ys.push(ids.slice(p+1,p+T+1));
        if(xs.length>=limit) break;
      }
      if(xs.length>=limit) break;
    }
    return {xs,ys};
  }
  async function loadFiles(files,onProgress=()=>{}) {
    const list=Array.from(files||[]);
    let count=0;
    for(let i=0;i<list.length;i++) {
      const raw=await list[i].text();
      const rows=parseJSONL(raw);
      state.texts.push(...rows); count+=rows.length;
      onProgress({file:list[i].name,rows:count,totalFiles:list.length});
    }
    return state.texts.length;
  }
  async function loadBundled(onProgress=()=>{}) {
    const paths=["../datasets/knowledge.jsonl","../datasets/coding-skills.jsonl"];
    for(const path of paths) {
      const response=await fetch(path);
      if(!response.ok) throw new Error("Не удалось загрузить "+path+" ("+response.status+"). Откройте через локальный сервер или выберите JSONL вручную.");
      const raw=await response.text(), rows=parseJSONL(raw);
      state.texts.push(...rows); onProgress({file:path.split("/").pop(),rows:state.texts.length,totalFiles:2});
    }
    return state.texts.length;
  }
  async function train(opts={},onUpdate=()=>{}) {
    if(state.busy) throw new Error("Обучение уже запущено.");
    if(state.texts.length<2) throw new Error("Сначала загрузите датасеты.");
    state.busy=true; state.stop=false;
    let X=null,Y=null,optimizer=null;
    try {
      await tf.ready();
      const T=Math.max(8,Math.min(64,+opts.context||32));
      const D=Math.max(8,Math.min(64,+opts.embedding||32));
      const limit=Math.max(16,Math.min(1200,+opts.limit||240));
      const epochs=Math.max(1,Math.min(20,+opts.epochs||2));
      state.tok=tokenizer(state.texts.join("\n"));
      const ds=samples(state.tok,T,limit);
      if(ds.xs.length<2) throw new Error("Недостаточно текста для выбранного размера контекста.");
      if(state.net) variables(state.net).forEach(v=>v.dispose());
      state.net=initNet(state.tok.vocab.length,T,D);
      optimizer=tf.train.adam(Math.max(.00001,Math.min(.01,+opts.lr||.001)));
      state.optimizer=optimizer;
      X=tf.tensor2d(ds.xs,[ds.xs.length,T],"int32"); Y=tf.tensor2d(ds.ys,[ds.ys.length,T],"int32");
      state.samples=ds.xs.length;
      onUpdate({type:"start",params:parameterCount(state.net),vocab:state.tok.vocab.length,samples:ds.xs.length,epochs});
      const batch=Math.min(4,ds.xs.length);
      for(let ep=0;ep<epochs&&!state.stop;ep++) {
        let total=0,steps=0;
        for(let p=0;p<ds.xs.length&&!state.stop;p+=batch) {
          const end=Math.min(p+batch,ds.xs.length), xb=X.slice([p,0],[end-p,T]), yb=Y.slice([p,0],[end-p,T]);
          const vg=tf.variableGrads(()=>tf.tidy(()=>{
            const logits=forward(state.net,xb), labels=tf.oneHot(yb,state.net.V);
            return tf.neg(tf.mean(tf.sum(labels.mul(tf.logSoftmax(logits,-1)),-1)));
          }),variables(state.net));
          const loss=vg.value.dataSync()[0];
          optimizer.applyGradients(vg.grads);
          vg.value.dispose(); Object.values(vg.grads).forEach(g=>g.dispose()); xb.dispose(); yb.dispose();
          total+=loss;steps++;
          state.lastLoss=loss;
          onUpdate({type:"step",epoch:ep+1,epochs,step:steps,steps:Math.ceil(ds.xs.length/batch),loss,progress:((ep+(p+batch)/ds.xs.length)/epochs)*100});
          if(steps%4===0) await new Promise(r=>setTimeout(r,0));
        }
        onUpdate({type:"epoch",epoch:ep+1,epochs,loss:total/Math.max(1,steps),progress:((ep+1)/epochs)*100});
      }
      onUpdate({type:state.stop?"stopped":"done",progress:state.stop?0:100,loss:state.lastLoss});
      return {stopped:state.stop,params:parameterCount(state.net),loss:state.lastLoss,samples:ds.xs.length};
    } finally {
      if(X)X.dispose(); if(Y)Y.dispose(); if(optimizer)optimizer.dispose();
      state.optimizer=null;state.busy=false;
    }
  }
  function stop(){state.stop=true;}
  async function generate(prompt,maxTokens=100) {
    if(!state.net||!state.tok) throw new Error("Модель ещё не обучена и checkpoint не загружен.");
    const n=state.net, t=state.tok;
    let ids=t.encode(String(prompt||""));
    if(!ids.length) ids=[1];
    const out=[];
    for(let i=0;i<Math.max(1,Math.min(180,+maxTokens||80));i++) {
      const context=ids.slice(-n.T); while(context.length<n.T) context.unshift(0);
      const x=tf.tensor2d([context],[1,n.T],"int32");
      const logits=forward(n,x);
      const last=logits.slice([0,n.T-1,0],[1,1,n.V]).reshape([n.V]);
      const probs=tf.softmax(last).dataSync();
      let r=Math.random(),next=1;
      for(let j=0;j<probs.length;j++){r-=probs[j];if(r<=0){next=j;break;}}
      x.dispose();logits.dispose();last.dispose();
      ids.push(next);out.push(next);
      if(next===0)break;
      if(i%20===19) await new Promise(r=>setTimeout(r,0));
    }
    return String(prompt||"")+t.decode(out);
  }
  function exportCheckpoint() {
    if(!state.net||!state.tok) throw new Error("Нет обученной модели.");
    return Promise.all(Object.entries(state.net).filter(([,v])=>v instanceof tf.Tensor).map(async([k,v])=>[k,{shape:v.shape,values:Array.from(await v.data())}]))
      .then(entries=>JSON.stringify({format:"cracken-1.0-rc",config:{T:state.net.T,D:state.net.D,V:state.net.V,vocab:state.tok.vocab},weights:Object.fromEntries(entries)}));
  }
  async function importCheckpoint(file) {
    const d=JSON.parse(await file.text());
    if(d.format!=="cracken-1.0-rc")throw new Error("Неподдерживаемый checkpoint.");
    if(state.net)variables(state.net).forEach(v=>v.dispose());
    state.net=initNet(d.config.V,d.config.T,d.config.D);
    for(const [k,w] of Object.entries(d.weights)){const v=tf.tensor(w.values,w.shape);state.net[k].assign(v);v.dispose();}
    const vocab=d.config.vocab,map=new Map(vocab.map((c,i)=>[c,i]));
    state.tok={vocab,encode:s=>[...s].map(c=>map.get(c)??1),decode:ids=>ids.map(i=>vocab[i]||"").filter(c=>c!=="<PAD>"&&c!=="<UNK>").join("")};
    return {params:parameterCount(state.net),vocab:vocab.length};
  }
  window.CrackenEngine={state,loadFiles,loadBundled,train,stop,generate,exportCheckpoint,importCheckpoint,parameterCount};
})();