#!/usr/bin/env python3
"""R550 P6 passive planner diagnostics. Run on robot with ROS 2 Humble sourced."""
import math, time, json, sys, os, shlex, subprocess
from collections import deque
from pathlib import Path
from datetime import datetime

P6 = (-3.540314913, 4.291636944)

def cell(xy, origin, r, w, h, rounded=True):
    x,y = [(v-o)/r for v,o in zip(xy,origin)]
    if not (x>=0 and y>=0): return None
    i,j = math.floor(x+0.5*rounded),math.floor(y+0.5*rounded)
    return (i,j) if i<w and j<h else None

def assess(data,w,h,s,g):
    if g is None: return '目标超出地图'
    if s is None: return '起点超出地图'
    cost=data[g[0]+g[1]*w]
    if cost>=253:
        return {253:'目标在内切膨胀区',254:'目标为致命障碍',255:'目标为未知区'}[cost]
    # Pad the grid so horizontal and diagonal steps never wrap between rows.
    stride=w+2
    free=bytearray(stride*(h+2))
    mask=bytes([1])*253+bytes(3)
    for y in range(h):
        p=(y+1)*stride+1
        free[p:p+w]=bytes(data[y*w:(y+1)*w]).translate(mask)
    a,b=(s[1]+1)*stride+s[0]+1,(g[1]+1)*stride+g[0]+1
    # Like NavFn, clear only the robot's own cell in this diagnostic copy.
    free[a]=1
    seen=bytearray(len(free))
    seen[a]=1
    q=deque([a])
    corners=deque()
    moves=(-1,1,-stride,stride,-stride-1,-stride+1,stride-1,stride+1)
    # First exhaust paths without corner cutting. Then expand any deferred
    # diagonal-only connections, marking them as unsuitable for driving.
    for relaxed in (False,True):
        if relaxed:
            while corners:
                k=corners.popleft()
                if seen[k]==2:
                    seen[k]=1
                    q.append(k)
        while q:
            k=q.popleft()
            if k==b:
                if relaxed:
                    return '八邻域仅斜穿障碍角连通，不可据此判定实车可通行'
                return '八邻域连通（禁止切角），需核对规划时刻、插件与路径提取'
            for step in moves:
                n=k+step
                if not free[n] or seen[n]==1: continue
                if not relaxed and step not in (-1,1,-stride,stride):
                    vertical=stride if step>0 else -stride
                    if not (free[k+vertical] and free[n-vertical]):
                        if not seen[n]:
                            seen[n]=2
                            corners.append(n)
                        continue
                seen[n]=1
                q.append(n)
    return '八邻域不连通，检查起点周边、门口和未知区域'

def main():
    if '--vm' in sys.argv:
        cmd='source /opt/ros/humble/setup.bash && source ~/wheeltec_ros2/install/setup.bash && export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1 && python3 -u -'
        return subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','r550','bash -c '+shlex.quote(cmd)],input=Path(__file__).read_bytes()).returncode
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from tf2_ros import Buffer, TransformListener
    from nav2_msgs.srv import GetCostmap
    from nav_msgs.msg import Path as Plan
    from rcl_interfaces.msg import Log
    rclpy.init(args=[])
    node=rclpy.create_node('r550_p6_planner_watch')
    buf=Buffer()
    listener=TransformListener(buf,node)
    cli=node.create_client(GetCostmap,'/global_costmap/get_costmap')
    out=Path.home()/'.local/state/r550'/datetime.now().strftime('p6_watch_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('记录目录',out,'目标 P6',P6,'八邻域检测，未知区禁行，单独标记斜穿障碍角')
    plan={}
    ring=deque(maxlen=3)
    until=0
    due=0
    def log(text):
        line=datetime.now().isoformat(timespec='milliseconds')+' '+text
        print(line,flush=True)
        with (out/'events.log').open('a') as f: print(line,file=f)
    def got_plan(m):
        if not m.poses: return
        plan.update(frame=m.header.frame_id,stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9,
                    xy=[[p.pose.position.x,p.pose.position.y] for p in m.poses])
    def save(pair):
        info,data=pair
        p=out/str(info['time_ns'])
        if p.with_suffix('.json').exists(): return
        p.with_suffix('.bin').write_bytes(data)
        p.with_suffix('.json').write_text(json.dumps(info,ensure_ascii=False))
        w,h=info['size']
        raw=bytearray(3*w*h)
        pixels=b''.join(data[y*w:(y+1)*w] for y in range(h-1,-1,-1))
        for channel,tail in enumerate(((255,255,128),(165,0,128),(0,0,128))):
            table=(bytes(range(255,2,-1)) if channel<2 else bytes([255])*253)+bytes(tail)
            raw[channel::3]=pixels.translate(table)
        def dot(i,j,color):
            if 0<=i<w and 0<=j<h:
                k=((h-1-j)*w+i)*3
                raw[k:k+3]=color
        for xy in info['last_plan'].get('xy',[]):
            ij=cell(xy,info['origin'],info['resolution'],w,h,False)
            if ij: dot(*ij,b'\x00\x99\x44')
        for pos,color in [(info['start'],b'\x00\x00\xff'),(info['goal'],b'\xff\x00\xff')]:
            if pos:
                for t in range(-5,6):
                    for d in (-5,5):
                        dot(pos[0]+t,pos[1]+d,color)
                        dot(pos[0]+d,pos[1]+t,color)
        p.with_suffix('.ppm').write_bytes(('P6\n%d %d\n255\n'%(w,h)).encode()+raw)
    def event(m):
        nonlocal until,due
        if not any(t in m.msg.lower() for t in ('failed to create plan','failed to generate a valid path','optimizer fail','outside','off the global','robot to stop','robot to slowdown','robot to continue','extrapolation','goal failed','no path found')): return
        log(f'{m.name} {m.stamp.sec}.{m.stamp.nanosec:09d} {m.msg}')
        if any(t in m.msg.lower() for t in ('failed to create plan','failed to generate a valid path','optimizer fail','goal failed')):
            if time.monotonic()>until: due=0
            until=time.monotonic()+2.5
            for pair in ring: save(pair)
    node.create_subscription(Plan,'/plan',got_plan,qos_profile_sensor_data)
    node.create_subscription(Log,'/rosout',event,qos_profile_sensor_data)
    try:
        while not cli.wait_for_service(timeout_sec=3): print('等待全局代价地图服务，请检查工作台和 ROS 域')
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.1)
            if time.monotonic()<due: continue
            due=time.monotonic()+1
            f=cli.call_async(GetCostmap.Request())
            rclpy.spin_until_future_complete(node,f,timeout_sec=2)
            if not f.done():
                f.cancel()
                log('全局代价地图服务超时')
                continue
            msg=f.result().map
            m=msg.metadata
            w,h,r=m.size_x,m.size_y,m.resolution
            data=bytes(msg.data)
            if msg.header.frame_id!='map' or abs(m.origin.orientation.z)>1e-5 or r<=0 or len(data)!=w*h or not w*h:
                log('地图为空或坐标系不匹配');continue
            origin=(m.origin.position.x,m.origin.position.y)
            g=cell(P6,origin,r,w,h)
            gf=cell(P6,origin,r,w,h,False)
            try:
                tf=buf.lookup_transform('map','base_footprint',rclpy.time.Time())
                t=tf.transform.translation
                xy=(t.x,t.y)
                ts=tf.header.stamp.sec+tf.header.stamp.nanosec/1e9
            except Exception:
                xy=ts=None
            s=cell(xy,origin,r,w,h) if xy else None
            def cost(p): return data[p[1]*w+p[0]] if p else None
            verdict=assess(data,w,h,s,g) if xy else '缺少 TF'
            last=dict(plan)
            end=last.get('xy', [None])[-1]
            age=round(time.time()-ts,2) if ts else None
            map_stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            path_age=round(time.time()-last['stamp'],2) if last else None
            info=dict(map_stamp=map_stamp,time_ns=time.time_ns(),size=[w,h],resolution=r,origin=origin,start=s,goal=g,goal_floor=gf,pose=xy,tf_stamp=ts,last_plan=last,verdict=verdict)
            info.update(connectivity=8, corner_cutting='diagnostic_only')
            ring.append((info,data))
            if time.monotonic()<until: save(ring[-1])
            log(f'起点={cost(s)} P6(round/floor)={cost(g)}/{cost(gf)} 地图年龄={time.time()-map_stamp:.2f}s TF年龄={age}s 路径年龄={path_age}s 上次路径终点={end} {verdict}')
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
if __name__=='__main__': sys.exit(main())
