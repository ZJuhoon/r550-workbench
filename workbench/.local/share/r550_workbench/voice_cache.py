import concurrent.futures,sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'robocup_voice'))
import voice_edge_demo as voice
ROOMS=['客厅','卧室','书房','餐厅']
OBJECTS={'apple':'苹果','cup':'杯子','bottle':'瓶子','book':'书','cell phone':'手机','remote':'遥控器','banana':'香蕉','orange':'橙子','chair':'椅子','dining table':'桌子','tv':'电视','person':'人'}
MEASURE={'book':'一本','bottle':'一个','cell phone':'一部','chair':'一把','dining table':'一张','tv':'一台','person':'一位','banana':'一根','remote':'一个'}
def arrival(room): return f'我已到达{room}。'
def detection(room,label):
    if label=='person': return f'我在{room}发现有人。'
    return f'我在{room}发现了{MEASURE.get(label,"一个")}{OBJECTS[label]}。'
def cache(text):
    p=voice._cache_path(text)
    if p.is_file() and p.stat().st_size>0: return p
    voice.CACHE_DIR.mkdir(exist_ok=True)
    voice._synthesize_to_cache(text,p)
    return p

def main():
    first=arrival(ROOMS[0]); cache(first); print('EDGE_PROBE_PASS',flush=True)
    texts=[arrival(r) for r in ROOMS]+[detection(r,k) for r in ROOMS for k in OBJECTS]
    fail=0
    def job(t):
        try: cache(t); return (t,None)
        except Exception as e: return (t,str(e))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for t,e in pool.map(job,texts):
            if e: fail+=1; print('FAIL',t,e,flush=True)
    print(f'CACHE {len(texts)-fail}/{len(texts)}',flush=True)
    if fail: sys.exit(1)
if __name__=='__main__': main()