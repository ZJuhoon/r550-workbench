# R550 云端工作台

公网入口为 `https://example.com/robocup/`。浏览器只能调用白名单动作，不能执行
shell，也不能直接发布 `/cmd_vel`。云端命令由运行在控制电脑/工作台上的
`cloud_bridge.py` 主动拉取，再写入 `r550_workbench.py` 已经监听的
`/tmp/r550_workbench_command.json`；工作台仍执行原有定位、雷达、Nav2、避障、
视觉和短测门控。

## 服务端环境

以下变量放在 `/etc/robocup/robocup.env`，文件权限建议 `0600`：

```text
ROBOCUP_SESSION_SECRET=<至少32字符随机值>
ROBOCUP_BRIDGE_TOKEN=<至少32字符随机值>
ROBOCUP_ADMIN_USER=admin
ROBOCUP_ADMIN_PASSWORD_HASH=pbkdf2_sha256$...
ROBOCUP_DATA_DIR=/opt/robocup/data
ROBOCUP_COOKIE_SECURE=1
ROBOCUP_ALLOWED_ORIGINS=https://example.com
```

密码哈希由 `app.make_password_hash()` 生成，服务端不保存明文密码。

## 车端桥接

在工作台所在 Ubuntu 上配置：

```bash
export ROBOCUP_BRIDGE_TOKEN='与服务器相同的桥接令牌'
export ROBOCUP_CLOUD_URL='https://example.com/robocup'
python3 cloud_bridge.py
```

桥接程序只需主动访问公网 HTTPS，不要求小车或控制电脑具有公网 IP。若桥接
离线，网页会明确显示离线，排队的控制命令不会伪造执行成功。

长期运行时可参考 `cloud_bridge.service.example`，把同样的
`ROBOCUP_BRIDGE_TOKEN` 放入 `~/.config/r550/cloud_bridge.env`（权限
`0600`），然后安装为用户级 systemd 服务。不要把这个令牌写进命令历史、
README 或源代码。

## 支持的远程动作

`initial_pose`、`ready`、`short`、`go`、`exit`、`exit_auto`、
`start_vision`、`start_nav`、`navigate`、`search`、`cruise`、`stop`、`status`。
其中 `navigate` 和 `search` 必须带一句受工作台解析器约束的任务文本。
