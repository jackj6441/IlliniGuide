"""python chaos.py SCENARIO: real router + simulated engines over HTTP, one process."""
import asyncio,json,os,random,sys,time,logging
os.environ.update(SIM_KV_TOKENS="32368",SIM_STEP_MS="20",SIM_MAX_SEQS="32",SIM_CHARS_PER_TOKEN="3.56",ROUTER_MAX_INFLIGHT="10")
import httpx,uvicorn
from scripts.trace_shape import load
from scripts.router_compare import SHAPE,valid
from scripts import vllm_sim
from router.main import create_app
from router.policy import Picker,Replica
SC=json.loads(sys.argv[1]); base=int(sys.argv[2])
# SC: kinds per replica: ok|dead|always500|hang ; burst: [indexes], at, for ; rate turns/s ; poison per s ; policy ; dur
class Wrap:
    def __init__(s,app): s.app=app; s.bad=False
    async def __call__(s,scope,receive,send):
        if scope["type"]!="http" or not scope["path"].endswith("completions"): return await s.app(scope,receive,send)
        body=b""; more=True
        while more:
            m=await receive(); body+=m.get("body",b""); more=m.get("more_body",False)
        if s.bad or b"POISON" in body:
            await send({"type":"http.response.start","status":500,"headers":[(b"content-type",b"application/json")]})
            await send({"type":"http.response.body","body":b'{"error":"x"}'}); return
        sent=False
        async def rec():
            nonlocal sent
            if not sent: sent=True; return {"type":"http.request","body":body,"more_body":False}
            return await receive()
        await s.app(scope,rec,send)
async def serve(app,port):
    srv=uvicorn.Server(uvicorn.Config(app,port=port,log_level="critical")); srv.install_signal_handlers=lambda:None
    t=asyncio.create_task(srv.serve())
    while not srv.started: await asyncio.sleep(.05)
    return srv
import router.main as RM
from router.canary import Canary
if SC.get("pods",1)>1:
    os.environ["ROUTER_PEERS"]="routers"
    async def two(_): return ["a"]*SC["pods"]
    RM.discover=two
if SC.get("no500retry"): RM.RETRY_STATUS=RM.RETRY_STATUS-{500}
if SC.get("fix"):
    old=Picker.full
    def full(self,m):
        st=[r for r in self.replicas if not r.canary]
        return bool(m) and any(r.inflight>=m for r in st) if not any(r.healthy for r in st) else old(self,m)
    Picker.full=full
async def main():
    random.seed(SC.get("seed",1)); logging.disable(logging.CRITICAL)
    wraps=[]; urls=[]
    for n,k in enumerate(SC["kinds"]):
        urls.append(f"http://127.0.0.1:{base+n+1}")
        w=Wrap(vllm_sim.create_app()); wraps.append(w)
        if k!="dead": await serve(w,base+n+1)
        if k=="always500": w.bad=True
    async with httpx.AsyncClient() as c:
        for n,k in enumerate(SC["kinds"]):
            if k=="hang": await c.post(urls[n]+"/sim/hang")
    new=SC.get("canary",[]); pks=[Picker([Replica(u,228,canary=i in new) for i,u in enumerate(urls)],"prefix") for _ in range(SC.get("pods",1))]; pk=pks[0]; cans=[Canary(SC.get("share",0)) for _ in pks]
    for i,p in enumerate(pks): await serve(create_app(picker=p,canary=cans[i]),base+50+i)
    turns=[t for s in valid(load(SHAPE)) for t in s["turns"]]
    T0=time.monotonic(); now=lambda:time.monotonic()-T0; done=[]; 
    cl=httpx.AsyncClient(base_url=f"http://127.0.0.1:{base}",timeout=30,limits=httpx.Limits(max_connections=None))
    async def call(body,shed,pod=0):
        for a in range(3):
            try:
                r=await cl.post(f"http://127.0.0.1:{base+50+pod}/v1/chat/completions",json=body,headers={"x-sheddable":"1"} if shed else {})
                if r.status_code<500: return "ok" if r.status_code==200 else "shed"
            except httpx.ReadTimeout: return "timeout"
            except httpx.HTTPError: pass
            if a<2: await asyncio.sleep(.5*2**a)
        return "failed"
    async def turn(t):
        b=now(); res="ok"; pod=random.randrange(len(pks))
        for i,c in enumerate(t):
            res=await call(c["request"]|{"model":"simulated"},i==0,pod)
            if res!="ok": break
        done.append((b,now()-b,res))
    async def poison():
        while SC.get("poison"):
            await asyncio.sleep(1/SC["poison"])
            asyncio.create_task(call({"model":"simulated","messages":[{"role":"user","content":"POISON"+str(random.random())}]},False))
    async def burst():
        for at,dur,idx in SC.get("bursts",[]):
            await asyncio.sleep(max(0,at-now()))
            for i in idx: wraps[i].bad=True
            await asyncio.sleep(dur)
            for i in idx: wraps[i].bad=False
    out=[]
    async def watch():
        while True:
            out.append((round(now()),[sum(x) for x in zip(*[[r.inflight for r in p.replicas] for p in pks])],"".join("U" if all(x) else "u" if any(x) else "." for x in zip(*[[r.healthy for r in p.replicas] for p in pks])))); await asyncio.sleep(1)
    bg=[asyncio.create_task(f()) for f in (poison,burst,watch)]; ts=[]
    while now()<SC["dur"]:
        await asyncio.sleep(random.expovariate(SC["rate"])); ts.append(asyncio.create_task(turn(random.choice(turns))))
    await asyncio.gather(*ts); await asyncio.sleep(1)
    print("SCENARIO",json.dumps(SC))
    print("t inflight up:"," ".join(f"{t}:{'/'.join(map(str,i))}{h}" for t,i,h in out if t%10==0 and t<=SC["dur"]+20))
    w=SC.get("win",30)
    for a in range(0,int(SC["dur"]),w):
        d=[x for x in done if a<=x[0]<a+w]; c={}
        for x in d: k=("in15" if x[1]<=15 else "late") if x[2]=="ok" else x[2]; c[k]=c.get(k,0)+1
        print(f"  {a}-{a+w}s: {len(d)} turns {c}")
    out2=[h for t,i,h in out if t<SC["dur"]]; n=len(urls)
    print("  seconds up per replica",[sum(h[k] in "Uu" for h in out2) for k in range(n)],"of",len(out2),"max inflight",max(max(i) for _,i,_ in out),"end state",[(r.inflight,r.pending,r._waiting) for p in pks for r in p.replicas],"canary",[c.stopped for c in cans])
    sys.stdout.flush(); os._exit(0)
asyncio.run(main())
