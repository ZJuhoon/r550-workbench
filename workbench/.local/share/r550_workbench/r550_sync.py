import os,time,uuid,subprocess
import cloud_bridge as b
token=os.environ["ROBOCUP_BRIDGE_TOKEN"]
base="https://sievox.cn/robocup/api/bridge/"
def request(path,body=None):
    return b.request_json('GET' if body is None else 'POST',base+path,token,body,timeout=6)
def active():
    return subprocess.run(['pgrep','-u',str(os.getuid()),'-f',r'^\S*python\S* .*[/]r550_workbench\.py( |$)'],stdout=subprocess.DEVNULL).returncode==0
last=0
while True:
    try:
        if time.monotonic()-last>=4:
            state={}
            if active():
                ok,_,_,ack=b.execute(dict(id='sync-'+uuid.uuid4().hex,action='status'),2)
                if ok:state=ack.get('snapshot') or {}
            request('heartbeat',dict(connected=bool(state),detail='同步中' if state else '等待工作台',snapshot={**b.status_snapshot(),**state}))
            last=time.monotonic()
        command=request('poll').get('command')
        if command:
            if not active() or abs(time.time()-command.get('created_unix',0))>12:
                ok,status,detail,ack=False,'blocked','工作台未启动或请求已过期',None
            else:
                ok,status,detail,ack=b.execute(command,12)
            request('ack',dict(command_id=command['id'],ok=ok,status=status,detail=detail,snapshot=(ack or {}).get('snapshot')))
    except Exception as e:
        print(type(e).__name__,getattr(e,'code',''),flush=True)
        time.sleep(2)
    time.sleep(1.5)
