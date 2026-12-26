"""Fabrique la page quiz_smc.html à partir de setups_smc.json (créé par smc_reperage.py).

Ouvre ensuite quiz_smc.html par un double-clic : elle s'ouvre dans Chrome, sans internet.
Pour chaque setup, tu vois le graphique jusqu'à la bougie à mèche et tu réponds « je prends » ou « je ne prends pas ».
Tu peux t'arrêter quand tu veux : le bilan se fait sur les cas déjà jugés. Tes réponses sont gardées dans le navigateur.

Les cas sont mélangés au hasard (pas dans l'ordre du temps), pour qu'un arrêt en cours de route ne fausse rien.
Ne passe aucun ordre.
"""
import json
import random
from pathlib import Path

DOSSIER = Path(__file__).parent
MAX_CAS = 200           # nombre de cas mis dans la page (tous si moins). Monte-le pour en avoir plus.
GRAINE = 7              # même graine = même ordre à chaque fabrication

PAGE = r"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Je prends ou je ne prends pas ? (SMC)</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
[hidden]{display:none!important}
:root{--f:#fff;--t:#161a1e;--g:#6b7480;--l:#d9dde3;--h:#0f9d76;--b:#d6455d;--z:rgba(90,110,220,.20)}
@media (prefers-color-scheme:dark){:root{--f:#14171b;--t:#e8eaed;--g:#97a0ab;--l:#2c323a;--h:#2fbf94;--b:#ef6b80;--z:rgba(130,150,255,.24)}}
body{margin:0 auto;max-width:1100px;padding:14px;background:var(--f);color:var(--t);font:15px/1.5 system-ui,sans-serif}
h1{font-size:19px;margin:0 0 2px}p{margin:4px 0;color:var(--g)}
#info{color:var(--t)}
canvas{width:100%;height:min(66vh,560px);display:block;margin:8px 0}
button{font:inherit;padding:10px 18px;border-radius:8px;border:1px solid var(--l);background:transparent;color:var(--t);cursor:pointer}
button.o{background:var(--h);border-color:var(--h);color:#fff}button.n{background:var(--b);border-color:var(--b);color:#fff}
button.p{padding:6px 12px}
.r{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:6px 0}
table{border-collapse:collapse;margin:10px 0}td,th{border-bottom:1px solid var(--l);padding:6px 12px;text-align:left}
textarea{width:100%;height:70px;background:transparent;color:var(--t);border:1px solid var(--l);border-radius:8px}
.v{color:var(--h);font-weight:600}.x{color:var(--b);font-weight:600}
</style></head><body>
<h1>Je prends ou je ne prends pas ?</h1>
<p id="info"></p>
<canvas id="c"></canvas>
<div class="r" id="choix">
  <button class="o" id="oui">Je prends (O)</button><button class="n" id="non">Je ne prends pas (N)</button>
  <button class="p" id="moins" title="voir plus de bougies">Zoom − (−)</button><button class="p" id="plus" title="voir moins de bougies">Zoom + (+)</button>
  <button class="p" id="retour">↶ Annuler la dernière (Retour)</button><button class="p" id="fin">Terminer et voir le bilan</button>
</div>
<p id="aide">Le graphique s'ajuste aux bougies affichées, comme quand tu étires le tien (le zoom règle le nombre de bougies, l'order block reste toujours visible). Le bloc bleu est l'order block.
Les traits montrent l'entrée à la clôture de la bougie à mèche, le stop, et l'objectif à 2 fois le risque.</p>
<div id="bilan" hidden></div>
<script>
const CAS=__DONNEES__, CLE="smc-quiz-v1";
let S={rep:{},histo:[],nb:70};
try{const s=JSON.parse(localStorage.getItem(CLE));if(s&&s.rep)S=Object.assign(S,s)}catch(e){}
const $=id=>document.getElementById(id), css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const sauve=()=>{try{localStorage.setItem(CLE,JSON.stringify(S))}catch(e){}};
const reponses=()=>CAS.filter(x=>x.id in S.rep);
const prochain=()=>CAS.findIndex(x=>!(x.id in S.rep));
let mode="quiz", vu=0, liste=[];

function pas(r){const p=Math.pow(10,Math.floor(Math.log10(r/6))), m=(r/6)/p;return (m<1.5?1:m<3.5?2:m<7.5?5:10)*p}
function dessine(x,revele){
  const cv=$("c"),r=devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
  cv.width=W*r;cv.height=H*r;const g=cv.getContext("2d");g.setTransform(r,0,0,r,0,0);
  const D=60,T=10,B=10,debut=Math.max(0,Math.min(x.coupe-S.nb+1,x.k-12));   // l'order block est toujours visible
  const fin=revele?Math.min(x.bougies.length-1,Math.max(x.fin+2,x.coupe+8)):x.coupe;
  const b=x.bougies.slice(debut,fin+1), n=b.length+(revele?3:Math.max(6,Math.round(S.nb*.12)));
  let min=Math.min(x.zone[1],x.stop,...b.map(c=>c[2])), max=Math.max(x.zone[0],x.stop,...b.map(c=>c[1]));
  if(x.entree>max)max=x.entree;if(x.entree<min)min=x.entree;
  const m=(max-min)*.06;min-=m;max+=m;
  const w=(W-D-8)/n, X=i=>4+i*w, Y=v=>T+(max-v)/(max-min)*(H-T-B), P=v=>(x.base+v).toFixed(2);
  g.font="12px system-ui";g.textBaseline="middle";
  const st=pas(max-min);
  for(let v=Math.ceil((min+x.base)/st)*st;v<max+x.base;v+=st){const y=Y(v-x.base);
    g.strokeStyle=css("--l");g.setLineDash([]);g.beginPath();g.moveTo(0,y);g.lineTo(W-D,y);g.stroke();
    g.fillStyle=css("--g");g.fillText(v.toFixed(st<1?2:0),W-D+6,y)}
  const k0=Math.max(x.k-debut,0);
  g.fillStyle=css("--z");g.fillRect(X(k0),Y(x.zone[0]),W-D-X(k0),Y(x.zone[1])-Y(x.zone[0]));
  g.fillStyle=css("--g");g.fillText("order block",X(k0)+4,Y(x.zone[0])-8);
  b.forEach((c,i)=>{const col=c[3]>=c[0]?css("--h"):css("--b");g.strokeStyle=g.fillStyle=col;g.setLineDash([]);
    g.beginPath();g.moveTo(X(i)+w/2,Y(c[1]));g.lineTo(X(i)+w/2,Y(c[2]));g.stroke();
    g.fillRect(X(i)+w*.15,Y(Math.max(c[0],c[3])),Math.max(w*.7,1),Math.max(Math.abs(Y(c[0])-Y(c[3])),1))});
  const xc=X(x.coupe-debut)+w/2;
  [["entrée",x.entree,"--t"],["stop",x.stop,"--b"],["objectif",x.objectif,"--h"]].forEach(([nom,v,col])=>{
    g.strokeStyle=g.fillStyle=css(col);g.setLineDash([5,4]);g.textAlign="right";
    if(v>max||v<min){const haut=v>max;g.setLineDash([]);
      g.fillText((haut?"▲ ":"▼ ")+nom+" "+P(v),W-D-4,haut?T+8:H-B-8);g.textAlign="left";return}
    g.beginPath();g.moveTo(xc,Y(v));g.lineTo(W-D,Y(v));g.stroke();g.setLineDash([]);
    g.fillText(nom+" "+P(v),W-D-4,Y(v)-8);g.textAlign="left"});
  if(revele){g.strokeStyle=css("--g");g.setLineDash([2,3]);g.beginPath();g.moveTo(xc+w,0);g.lineTo(xc+w,H);g.stroke()}
}
const unite=x=>`${x.tf} · ${x.sens}`;
const risque=x=>`bougie à mèche de ${x.date.slice(11)} (Paris) · risque ${x.risque.toFixed(1)} $`;
function affiche(){
  mode="quiz";$("bilan").hidden=true;$("choix").hidden=false;$("aide").hidden=false;
  const i=prochain();if(i<0)return bilan();
  const x=CAS[i];
  $("info").textContent=`Réponses : ${Object.keys(S.rep).length} sur ${CAS.length} · ${unite(x)} · ${risque(x)}`;
  dessine(x,false);
}
function reponds(v){if(mode!=="quiz")return;const i=prochain();if(i<0)return;S.rep[CAS[i].id]=v;S.histo.push(CAS[i].id);sauve();affiche()}
function annule(){if(mode!=="quiz"||!S.histo.length)return;delete S.rep[S.histo.pop()];sauve();affiche()}
function zoom(d){S.nb=Math.max(20,Math.min(150,S.nb+d));sauve();mode==="quiz"?affiche():revoir(vu)}

const lf=[0];for(let i=1;i<3000;i++)lf[i]=lf[i-1]+Math.log(i);
const lc=(n,k)=>lf[n]-lf[k]-lf[n-k];
function hasard(N,K,n,w){let p=0;for(let i=w;i<=Math.min(n,K);i++){if(n-i>N-K||n-i<0)continue;p+=Math.exp(lc(K,i)+lc(N-K,n-i)-lc(N,n))}return p}
function ligne(nom,L){const n=L.length;if(!n)return `<tr><td>${nom}</td><td>0</td><td colspan="2">aucun</td></tr>`;
  const g=L.filter(x=>x.R>0).length,s=L.reduce((a,x)=>a+x.R,0),p=g/n;
  return `<tr><td>${nom}</td><td>${n}</td><td>${Math.round(100*p)} % (± ${Math.round(200*Math.sqrt(p*(1-p)/n))})</td><td>${(s/n>0?"+":"")+(s/n).toFixed(2)} R</td></tr>`}
function bilan(){
  mode="bilan";$("choix").hidden=true;$("aide").hidden=true;const B=$("bilan");B.hidden=false;
  const R=reponses(),pris=R.filter(x=>S.rep[x.id]),ref=R.filter(x=>!S.rep[x.id]);
  $("info").textContent=`Bilan sur ${R.length} cas jugés`;
  let hasardTxt="";
  if(pris.length&&ref.length){const K=R.filter(x=>x.R>0).length,w=pris.filter(x=>x.R>0).length;
    hasardTxt=`<p>Si tu avais choisi ${pris.length} cas au hasard parmi ces ${R.length}, tu aurais eu au moins ${w} gagnants dans <b>${(100*hasard(R.length,K,pris.length,w)).toFixed(0)} %</b> des tirages. En dessous de 5 %, ton œil devient intéressant ; au-dessus, le hasard suffit à expliquer.</p>`}
  const par=(champ,vals)=>vals.map(v=>ligne(`… pris, ${v}`,pris.filter(x=>x[champ]===v))).join("");
  B.innerHTML=`<table><tr><th></th><th>Cas</th><th>Gagnants</th><th>Moyenne par cas</th></tr>
  ${ligne("Ceux que tu prends",pris)}${ligne("Ceux que tu refuses",ref)}${ligne("Tous les cas jugés",R)}
  ${par("sens",["achat","vente"])}${par("tf",["M5","M15","M30","H1"])}</table>
  <p>R = le risque d'un trade. Avec un objectif de 2R, il faut 33 % de gagnants pour ne rien perdre. La parenthèse est la marge d'erreur (2 écarts-types) en points de pourcentage.</p>${hasardTxt}
  <div class="r"><button id="rev" class="p">Revoir avec la suite</button><button id="cont" class="p">Continuer le quiz</button><button id="zero" class="p">Tout recommencer</button></div>
  <p>Tes réponses, à copier dans resultats/reponses_quiz.txt :</p><textarea id="exp" readonly></textarea><div class="r"><button id="copie" class="p">Copier</button></div>`;
  $("exp").value="Quiz SMC : "+R.map(x=>x.id+"="+(S.rep[x.id]?"O":"N")).join(" ");
  $("rev").onclick=()=>{liste=R;revoir(0)};$("cont").onclick=affiche;
  $("zero").onclick=()=>{if(confirm("Effacer toutes tes réponses ?")){S.rep={};S.histo=[];sauve();affiche()}};
  $("copie").onclick=()=>{$("exp").select();try{document.execCommand("copy")}catch(e){}};
  $("c").getContext("2d").clearRect(0,0,9999,9999);
}
function revoir(i){
  if(!liste.length)liste=reponses();mode="revue";
  vu=(i+liste.length)%liste.length;const x=liste[vu];$("choix").hidden=true;
  const B=$("bilan");B.hidden=false;
  $("info").innerHTML=`Cas ${vu+1} sur ${liste.length} · ${unite(x)} · ${x.date} · tu as ${S.rep[x.id]?"pris":"refusé"} · `+
    (x.R>0?`<span class="v">GAGNANT +2R</span>`:`<span class="x">PERDANT −1R</span>`)+` (résolu après ${x.duree} bougies) · risque ${x.risque.toFixed(1)} $`;
  B.innerHTML=`<div class="r"><button class="p" id="pr">◀</button><button class="p" id="su">▶</button>
    <button class="p" id="moins2">Zoom −</button><button class="p" id="plus2">Zoom +</button><button class="p" id="bil">Retour au bilan</button></div>`;
  $("pr").onclick=()=>revoir(vu-1);$("su").onclick=()=>revoir(vu+1);$("bil").onclick=bilan;
  $("moins2").onclick=()=>zoom(10);$("plus2").onclick=()=>zoom(-10);
  dessine(x,true);
}
$("oui").onclick=()=>reponds(1);$("non").onclick=()=>reponds(0);$("retour").onclick=annule;
$("fin").onclick=()=>{liste=[];bilan()};$("moins").onclick=()=>zoom(10);$("plus").onclick=()=>zoom(-10);
addEventListener("keydown",e=>{const k=e.key;
  if(mode==="quiz"){if(k==="o"||k==="O")reponds(1);else if(k==="n"||k==="N")reponds(0);else if(k==="Backspace"){e.preventDefault();annule()}}
  if(mode==="revue"){if(k==="ArrowLeft")revoir(vu-1);if(k==="ArrowRight")revoir(vu+1)}
  if(k==="+"||k==="=")zoom(-10);if(k==="-")zoom(10)});
addEventListener("resize",()=>mode==="quiz"?affiche():mode==="revue"?revoir(vu):0);
affiche();
</script></body></html>
"""


def main():
    f = DOSSIER / "setups_smc.json"
    if not f.exists():
        raise SystemExit("setups_smc.json introuvable : lance d'abord smc_reperage.py.")
    cas = json.loads(f.read_text(encoding="utf-8"))
    random.Random(GRAINE).shuffle(cas)
    total = len(cas)
    cas = cas[:MAX_CAS]
    (DOSSIER / "quiz_smc.html").write_text(PAGE.replace("__DONNEES__", json.dumps(cas, separators=(",", ":"))),
                                           encoding="utf-8")
    print(f"{len(cas)} cas dans la page (sur {total} setups repérés).")
    print("Ouvre quiz_smc.html par un double-clic dans l'explorateur de fichiers : elle s'ouvre dans Chrome.")


if __name__ == "__main__":
    main()
