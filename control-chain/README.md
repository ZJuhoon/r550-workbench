# R550 四房间巡航与底盘速度下发

这是 2026-12-12 从 Ubuntu 虚拟机导出的控制链源码选集，供阅读、定位和对照。运行仍依赖原 ROS 2 Humble 工作空间、机器人配置及硬件。未包含 STM32 固件或电机闭环源码。

## 直接看速度下发

打开 [wheeltec_robot.cpp](turn_on_wheeltec_robot/src/wheeltec_robot.cpp)，搜索 Cmd_Vel_Callback。

- 479–480 行订阅 Twist 速度话题。
- 101–136 行处理线速度 x、y 和角速度 z，乘 1000 后拆分高低字节，计算校验并添加帧尾。
- 135–136 行在 akm_cmd_vel 为 none 时通过 Stm32_Serial.write 写入 STM32。第 92 行是另一种车型的回调，第 534 行在退出时发送停车帧。
- [base_serial.launch.py](turn_on_wheeltec_robot/launch/base_serial.launch.py) 第 40–50 行是默认非阿克曼分支，使用 /cmd_vel、/dev/wheeltec_controller、115200。雷达串口单独使用。

## 从目标到车轮的上位机链路

| 仅读取源码时的入口 | 作用 |
|---|---|
| [r550_cruise_task.py](r550_cruise_task.py) 的 select_leg 和 drive | 选择房间目标，验证路径并提交导航动作 |
| [r550_cruise_navigation.xml](r550_cruise_navigation.xml) 第 7 行 | FollowPath 指定 CruisePath |
| [field_run.py](field_run.py) 第 41–60、143–171 行 | 生成普通和巡航控制参数，巡航 vx_max 取配置值与 0.48 的较小值 |
| [controller_server.cpp](navigation2-humble/nav2_controller/src/controller_server.cpp) 第 468、519、551–555 行 | 调用控制器并发布速度请求。项目将控制器的 cmd_vel 重映射为 /cmd_vel_nav |
| [collision_monitor_node.cpp](navigation2-humble/nav2_collision_monitor/src/collision_monitor_node.cpp) 第 329–378、169–174 行 | 判断放行、减速或停车，发布 /cmd_vel |
| [wheeltec_robot.cpp](turn_on_wheeltec_robot/src/wheeltec_robot.cpp) 第 136 行 | 将最终速度指令写入底盘串口 |

[历史配置生成脚本](r550_install_collision_guard_v2.py) 仅用于查看话题重映射示例，不需要运行。当前部署时使用车端已有的导航配置。

## 区分速度指令和反馈

新版 field_run.py 在车端每次运行的 ~/.local/state/r550/diagnostics/field_*/speed_chain.csv 中记录 request_mps、filtered_mps、odom_mps，分别对应控制器请求、避障输出和里程计估计。缺失或过期样本留空。里程计估计仍需与实测位移核对。

field_run.py、r550_cruise_task.py 和 r550_cruise_navigation.xml 的 SHA-256 与最近车端部署一致。当前车端离线，底盘 C++、启动文件和 Nav2 源码来自虚拟机，尚未对照车端编译版本。修改串口封包比例会改变单位换算，速度调参应在控制器配置中进行。