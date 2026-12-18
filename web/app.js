"use strict";

const $ = id => document.getElementById(id);
const form = $("form");
const labels = {
  title:["心音生成器","Heart sound generator"],
  loading:["连接中","Connecting"], offline:["模型不可用","Model unavailable"],
  notReady:["暂时无法使用模型，请检查服务状态和模型权重。","Check the local server and model weights."],
  retry:["重新连接","Retry"], rhythm:["心率与听诊部位","Heart rate and site"], hr:["目标心率","Target heart rate"],
  less:["降低心率","Decrease heart rate"], more:["提高心率","Increase heart rate"],
  site:["听诊部位","Auscultation site"], AV:["主动脉瓣区","Aortic"], MV:["二尖瓣区","Mitral"],
  PV:["肺动脉瓣区","Pulmonary"], TV:["三尖瓣区","Tricuspid"],
  murmur:["收缩期杂音","Systolic murmur"], Present:["有","On"], Absent:["无","Off"], noMurmur:["无杂音","No murmur"],
  grade:["杂音等级","Grade"], timing:["时相","Timing"], shape:["形状","Shape"], unspecified:["不限","Any"],
  "Early-systolic":["收缩早期","Early systolic"], "Mid-systolic":["收缩中期","Mid systolic"],
  "Late-systolic":["收缩晚期","Late systolic"], Holosystolic:["全收缩期","Holosystolic"],
  Plateau:["平台形","Plateau"], Diamond:["菱形","Diamond"], Crescendo:["递增形","Crescendo"], Decrescendo:["递减形","Decrescendo"],
  support:["候选训练患者中有 % 人符合此部位和杂音条件，未限定心率。","Eligible patients matching site and murmur labels · % across all heart rates."],
  rare:["候选训练患者中仅 % 人符合此部位和杂音条件，未限定心率。样本很少。","Few matching patients in the eligible training pool · % across all heart rates."],
  unseen:["候选训练患者中没有此部位和杂音组合，未限定心率。仅供探索。","No eligible training patients match this site and murmur at any heart rate."],
  ignored:["无杂音时，等级、时相和形状不参与生成。","Grade, timing and shape are omitted when murmur is off."],
  seed:["随机种子","Seed"], random:["每次随机","Random"], randomize:["选取随机种子并固定","Pick a fixed random seed"],
  reset:["恢复默认","Reset"], generate:["生成心音","Generate"], busy:["生成中","Generating"],
  output:["合成心音","Synthesized audio"], wave:["波形","Waveform"], spectrum:["时频图","Spectrogram"],
  prompt:["点击「生成心音」后，在这里试听","Generate a clip to listen here"],
  running:["正在合成心音…","Synthesizing a heart sound…"],
  seek:["播放位置","Playback position"], play:["播放","Play"], pause:["暂停","Pause"], download:["下载 WAV","Save WAV"],
  failed:["生成失败，请重试。","Generation failed. Please try again."], audioError:["播放失败，请下载 WAV 试听。","Playback unavailable. Download the WAV to listen."],
  history:["最近生成","Recent clips"], reuse:["载入参数","Use settings"],
  caution:["仅供研究。等级、时相与形状是目标条件，未经临床验证。","For research only. Requested murmur labels have not been clinically verified."],
  partial:["有杂音","Murmur"], scheduled:["目标","Target"],
};
let lang = 0;
try { lang = localStorage.getItem("hsgen-lang")==="en" ? 1 : 0; } catch {}
const t = key => labels[key][lang];
let cfg = null, loading = true, busy = false, clip = null, mode = "wave";
let frame, started, context, source, offset = 0;
const clips = [];

function setRate(value) {
  $("rate").value = value;
  const {min, max, valueAsNumber} = $("rate");
  $("rate").style.setProperty("--pct", 100*(valueAsNumber-min)/(max-min)+"%");
  $("minus").disabled = valueAsNumber <= +min;
  $("plus").disabled = valueAsNumber >= +max;
}
function changeRate(value) {
  setRate(value);
  $("hr").value = $("rate").value;
}
$("rate").oninput = () => changeRate($("rate").value);
$("hr").oninput = () => setRate($("hr").value);
$("minus").onclick = () => changeRate(+$("hr").value-1);
$("plus").onclick = () => changeRate(+$("hr").value+1);
const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
$("randomize").onclick = () => { $("seed").value = newSeed(); };
form.onreset = () => requestAnimationFrame(() => {changeRate($("hr").value); updateLabels();});
function parameters() {
  const values = new FormData(form);
  return {
    hr:Number(values.get("hr")), site:values.get("site"), presence:values.get("presence"),
    grade:values.get("grade")||null, timing:values.get("timing")||null, shape:values.get("shape")||null,
    seed:values.get("seed")==="" ? newSeed() : Number(values.get("seed"))
  };
}
function updateLabels() {
  const absent = form.elements.presence.value === "Absent";
  $("features").disabled = absent;
  const info = $("support");
  info.dataset.rare = "false";
  info.textContent = absent ? t("ignored") : "";
  if (absent || !Array.isArray(cfg?.support)) return;
  const p = parameters();
  const n = cfg.support.find(row => ["site","grade","timing","shape"].every(key=>row[key]===p[key]))?.n ?? 0;
  info.dataset.rare = String(n<5);
  info.textContent = t(!n ? "unseen" : n<5 ? "rare" : "support").replace("%", n);
}
form.addEventListener("change", updateLabels);

function state() {
  $("status").dataset.status = loading ? "loading" : cfg?.ready ? "ready" : "offline";
  $("model").textContent = loading ? t("loading") : cfg?.ready ? [cfg.model,cfg.device?.toUpperCase()].filter(Boolean).join(" · ") : t("offline");
  $("config-error").hidden = !!cfg?.ready || loading;
  $("generate").disabled = busy || !cfg?.ready;
  $("generate").classList.toggle("busy",busy);
  $("generate-label").textContent = t(busy ? "busy" : "generate");
  $("prompt").textContent = clip ? "" : t(busy ? "running" : "prompt");
  $("spec").textContent = (cfg?.duration||4)+" s · "+(cfg?.sample_rate||4000)/1000+" kHz · PCM 16";
  updateLabels();
}
async function configure() {
  loading = true;
  state();
  try {
    const response = await fetch("/api/config",{cache:"no-store"});
    if (!response.ok) throw Error();
    cfg = await response.json();
    for (const id of ["rate","hr"]) {
      $(id).min = cfg.hr_min;
      $(id).max = cfg.hr_max;
    }
    $("low").textContent = cfg.hr_min;
    $("high").textContent = cfg.hr_max;
    changeRate($("hr").value);
  } catch { cfg = null; }
  loading = false;
  state();
  draw();
}
$("retry").onclick = configure;

function summary(p) {
  const attrs = p.presence==="Absent" ? [t("noMurmur")] : [
    p.grade?.split("/")[0] || t("partial"), p.timing && t(p.timing), p.shape && t(p.shape)
  ];
  return [t("scheduled")+" "+p.hr+" BPM",p.site,...attrs,t("seed")+" "+p.seed].filter(Boolean).join(" · ");
}
function describe() {
  $("clip-info").textContent = clip ? summary(clip.params) : "";
  $("history").parentElement.hidden = !clip;
  $("history").replaceChildren(...clips.map((item,i)=>new Option(summary(item.params),String(i),false,item===clip)));
}
$("reuse").onclick = () => {
  if (!clip) return;
  const p = clip.params;
  $("features").disabled = false;
  for (const [k,v] of Object.entries(p)) {
    if (p.presence==="Absent" && v===null) continue;
    form.elements[k].value = v ?? "";
  }
  changeRate(p.hr);
  updateLabels();
  $("hr").focus();
};
$("history").onchange = () => selectClip(clips[+$("history").value]);

// The server emits mono PCM16 WAV. Read chunks rather than assuming a 44-byte header.
function parseAudio(bytes) {
  const view = new DataView(bytes);
  const u32 = i => view.getUint32(i,true);
  const u16 = i => view.getUint16(i,true);
  let sampleRate;
  if (u32(0)!==0x46464952 || u32(8)!==0x45564157) throw Error();
  for (let at=12; at+8<=view.byteLength;) {
    const id=u32(at), size=u32(at+4);
    at+=8;
    if (at+size>view.byteLength) throw Error();
    if (id===0x20746d66 && size>=16 && u16(at)===1 && u16(at+2)===1 && u16(at+14)===16) sampleRate=u32(at+4);
    if (id===0x61746164 && sampleRate===cfg.sample_rate && size===sampleRate*cfg.duration*2) {
      const samples=new Float32Array(size/2);
      for (let i=0;i<samples.length;i++) samples[i]=view.getInt16(at+2*i,true)/32768;
      return {sampleRate,samples,duration:samples.length/sampleRate};
    }
    at += size+(size%2);
  }
  throw Error();
}
function selectClip(item) {
  stop();
  clip = item;
  $("play").disabled = $("seek").disabled = $("spectrum").disabled = false;
  $("seek").max = clip.duration;
  $("download").href = clip.url;
  $("download").download = "HSGen_"+Object.values(clip.params).filter(v=>v!==null).join("_").replaceAll("/","-")+".wav";
  $("download").removeAttribute("aria-disabled");
  $("cursor").hidden = true;
  describe();
  state();
  draw();
}
function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}
form.onsubmit = async event => {
  event.preventDefault();
  if (busy || !cfg?.ready) return;
  const params = parameters();
  showError("");
  busy = true;
  state();
  try {
    const res = await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(params)});
    if (!res.ok) {
      const result = await res.json().catch(()=>({}));
      showError([t("failed"),result.error].filter(Boolean).join(" "));
      return;
    }
    const bytes=await res.arrayBuffer();
    const item = {...parseAudio(bytes),params,url:URL.createObjectURL(new Blob([bytes],{type:"audio/wav"}))};
    clips.unshift(item);
    selectClip(item);
    if (clips.length>10) {URL.revokeObjectURL(clips.pop().url);describe();}
    $("player").scrollIntoView({block:"nearest"});
  } catch { showError(t("failed")); }
  finally { busy = false; state(); }
};

// Play at a browser-supported rate while preserving original WAV bytes for download.
function position() {
  return Math.min(clip.duration, source ? offset+context.currentTime-started : offset);
}
function tick() {
  const sec=clip ? position() : 0;
  const duration=clip?.duration||cfg?.duration||4;
  $("time").textContent=sec.toFixed(2)+" / "+duration.toFixed(2)+" s";
  $("cursor").style.left=100*sec/duration+"%";
  $("seek").value=sec;
  if (source) frame=requestAnimationFrame(tick);
}
function playButton() {
  $("play").setAttribute("aria-label",t(source ? "pause" : "play"));
  $("playicon").setAttribute("d",source ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M7 4 20 12 7 20z");
}
function stop(time=0) {
  cancelAnimationFrame(frame);
  if (source) {
    source.onended = null;
    source.stop();
    source.disconnect();
    source=null;
  }
  offset=time;
  playButton();
  tick();
}
function start() {
  if (offset>=clip.duration) offset=0;
  const {samples,sampleRate}=clip;
  const buffer=context.createBuffer(1,2*samples.length,2*sampleRate);
  const out=buffer.getChannelData(0);
  for(let i=0;i<samples.length;i++){
    out[2*i]=samples[i];
    out[2*i+1]=(samples[i]+(samples[i+1]??samples[i]))/2;
  }
  source=context.createBufferSource();
  source.buffer=buffer;
  source.connect(context.destination);
  source.onended=()=>{stop();$("cursor").hidden=true;};
  started=context.currentTime;
  source.start(started,offset);
  $("cursor").hidden=false;
  playButton();
  tick();
}
$("play").onclick = async () => {
  if (!clip) return;
  if (source) {stop(position());return;}
  try {
    context ??= new AudioContext();
    await context.resume();
    if (!source) start();
  } catch {stop();showError(t("audioError"));}
};
$("seek").oninput = () => {
  const playing=!!source;
  stop(+$("seek").value);
  $("cursor").hidden=false;
  if (playing) start();
};

// 100 ms Hann window, 10 ms hop, 20–500 Hz at 5 Hz spacing. Compute only on demand.
function spectrogram({sampleRate,samples,duration}) {
  const win=sampleRate/10, hop=sampleRate/100, frames=duration*100+1;
  const rms=Math.sqrt(samples.reduce((s,v)=>s+v*v,0)/samples.length)||1;
  const image=document.createElement("canvas");
  image.width=frames;
  image.height=97;
  const ctx=image.getContext("2d");
  const colors=["#130f29","#283b6e","#157880","#22b498","#9bdf91","#fff7b4"];
  const gradient=ctx.createLinearGradient(0,0,frames,0);
  colors.forEach((v,i)=>gradient.addColorStop(i/(colors.length-1),v));
  ctx.fillStyle=gradient;
  ctx.fillRect(0,0,frames,1);
  const palette=ctx.getImageData(0,0,frames,1).data;
  const raster=ctx.createImageData(frames,97);
  const cosine=new Float32Array(win),sine=new Float32Array(win);
  for(let y=0;y<97;y++) {
    for(let i=0;i<win;i++){
      const a=i*2*Math.PI*(500-y*5)/sampleRate;
      const weight=(1-Math.cos(2*Math.PI*i/win))/(rms*win);
      cosine[i]=Math.cos(a)*weight;
      sine[i]=Math.sin(a)*weight;
    }
    for(let x=0;x<frames;x++){
      let re=0,im=0;
      for(let i=0;i<win;i++){
        const j=Math.abs(x*hop+i-win/2);
        const v=samples[j<samples.length ? j : 2*samples.length-j-2];
        re+=v*cosine[i]; im+=v*sine[i];
      }
      const db=10*Math.log10(re*re+im*im+1e-14);
      const k=Math.round(Math.max(0,Math.min(1,(db+65)/70))*(frames-1))*4;
      raster.data.set(palette.subarray(k,k+4),(y*frames+x)*4);
    }
  }
  ctx.putImageData(raster,0,0);
  return image;
}
function draw() {
  const canvas=$("signal"),ctx=canvas.getContext("2d");
  const scale=window.devicePixelRatio || 1;
  const width=canvas.clientWidth,height=canvas.clientHeight,h=height-22;
  canvas.width=Math.round(width*scale);
  canvas.height=Math.round(height*scale);
  ctx.scale(scale,scale);
  const duration=clip?.duration||cfg?.duration||4;
  ctx.font="11px system-ui, sans-serif";
  ctx.textBaseline="bottom";
  if (mode==="spectrum" && clip) {
    clip.spectrum ??= spectrogram(clip);
    ctx.drawImage(clip.spectrum,0,0,width,h);
    ctx.fillStyle="#061522c9";
    ctx.fillRect(0,0,47,h);
    ctx.fillStyle="#f1fbff";
    ctx.fillText("500 Hz",4,15);
    ctx.fillText("200",4,h*300/480+6);
    ctx.fillText("20",4,h-1);
  } else {
    ctx.fillStyle="#e1fffc0c";
    for(let i=1;i<4;i++) ctx.fillRect(0,Math.round(h*i/4),width,1);
    if (clip) {
      ctx.fillStyle="#6ef0cf";
      const {samples}=clip;
      const peak=samples.reduce((m,v)=>Math.max(m,Math.abs(v)),.001);
      const factor=.48*h/peak;
      const bins=canvas.width;
      for(let x=0;x<bins;x++){
        const first=Math.floor(samples.length*x/bins),last=Math.floor(samples.length*(x+1)/bins);
        let lo=samples[first],hi=lo;
        for(let i=first+1;i<=last && i<samples.length;i++){
          lo=Math.min(lo,samples[i]); hi=Math.max(hi,samples[i]);
        }
        ctx.fillRect(x/scale,h/2-hi*factor,1.15/scale,Math.max(1/scale,(hi-lo)*factor));
      }
    }
  }
  for(let i=0;i<=duration*4;i++){
    const x=Math.round(i*width/(duration*4));
    ctx.fillStyle=i%4===0 ? "#ddfff420" : "#ddfff409";
    ctx.fillRect(Math.min(x,width-1),0,1,h);
    if (i%4===0){
      ctx.fillStyle="#a5bec3";
      ctx.textAlign=i===0?"left":i===duration*4?"right":"center";
      ctx.fillText(i/4+" s",x,height);
    }
  }
  $("signal").setAttribute("role","img");
  $("signal").removeAttribute("aria-hidden");
  $("signal").setAttribute("aria-label",clip ? t(mode)+" · "+summary(clip.params) : t("prompt"));
}
for(const button of ["wave","spectrum"]) $(button).onclick=()=>{
  mode=button;
  for (const id of ["wave","spectrum"]) $(id).setAttribute("aria-pressed",String(id===mode));
  draw();
};
new ResizeObserver(draw).observe($("graph"));
function translate(){
  document.documentElement.lang=lang?"en":"zh-CN";
  document.title="HSGen · "+t("title");
  $("language").lang=lang?"zh-CN":"en";
  $("language").textContent=lang?"中文":"English";
  document.querySelectorAll("[data-i]").forEach(node=>{node.textContent=t(node.dataset.i);});
  document.querySelectorAll("[data-label]").forEach(node=>{
    node.title=t(node.dataset.label);
    node.setAttribute("aria-label",node.title);
  });
  $("seed").placeholder=t("random");
  playButton();
  describe();
  state();
  draw();
}
$("language").onclick=()=>{
  lang=1-lang;
  try {localStorage.setItem("hsgen-lang",lang?"en":"zh");} catch {}
  translate();
};
translate();
configure();
