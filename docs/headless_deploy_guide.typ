// 工创赛上位机无屏主机部署与 systemd 开机自启指南
// 编译：typst compile docs/headless_deploy_guide.typ docs/headless_deploy_guide.pdf
#set page(
  paper: "a4",
  margin: (top: 2.0cm, bottom: 1.9cm, x: 1.9cm),
  numbering: "- 1 -",
  header: context {
    let p = counter(page).get().first()
    if p > 1 {
      set text(font: "Noto Sans CJK SC", size: 8.5pt, fill: luma(110), cjk-latin-spacing: none)
      [工创赛上位机无屏主机部署与 systemd 开机自启指南 #h(1fr) GongChuang Upper Machine]
      v(-0.4em)
      line(length: 100%, stroke: 0.5pt + luma(180))
    }
  },
)
#set text(
  font: "Noto Sans CJK SC",
  size: 10.2pt,
  lang: "zh",
  cjk-latin-spacing: none,
)
#set par(justify: false, leading: 0.85em, spacing: 0.7em)
#set heading(numbering: "1.1")
#show heading: it => {
  set text(font: "Noto Sans CJK SC", weight: "bold", cjk-latin-spacing: none)
  let size = if it.level == 1 { 14.5pt } else if it.level == 2 { 12pt } else { 10.6pt }
  let above = if it.level == 1 { 1.25em } else if it.level == 2 { 0.95em } else { 0.75em }
  let below = if it.level == 1 { 0.6em } else if it.level == 2 { 0.45em } else { 0.35em }
  block(sticky: true, above: above, below: below)[#text(size: size)[#it]]
}
#show raw.where(block: false): set text(
  font: "Noto Sans CJK SC",
  size: 1.25em,
  fill: rgb("#1a4971"),
  cjk-latin-spacing: none,
)
#show raw.where(block: true): set text(
  font: ("DejaVu Sans Mono", "Noto Sans Mono CJK SC"),
  size: 8.5pt,
)
#show raw.where(block: true): it => block(
  fill: luma(246),
  stroke: 0.5pt + luma(205),
  inset: 8.5pt,
  radius: 3pt,
  width: 100%,
  breakable: false,
  it,
)
#show table: set text(size: 9.2pt)
#show table: set par(leading: 0.6em, spacing: 0.4em)

#let note(title, body) = block(
  fill: rgb("#eef4fb"),
  stroke: 1pt + rgb("#8fb6e8"),
  radius: 4pt,
  inset: 9pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#1a5fb4"))[#title]
  #v(0.25em)
  #body
]

#let warn(title, body) = block(
  fill: rgb("#fdf4e8"),
  stroke: 1pt + rgb("#e6a23c"),
  radius: 4pt,
  inset: 9pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#b86e00"))[#title]
  #v(0.25em)
  #body
]

// ── 标题区 ──────────────────────────────────────────────────────────────
#align(center)[
  #text(20pt, weight: "bold")[工创赛上位机无屏部署与开机自启指南]
  #v(0.45em)
  #text(11.5pt, fill: luma(80))[基于 systemd 用户级服务的无显示屏 Linux 主机标准化部署手册]
  #v(0.8em)
  #text(9.5pt, fill: luma(100))[
    主程序入口：`run_upper.py` · 服务模板：`deploy/gongchuang-upper.service` · 配置文件：`config.yaml`
  ]
]
#v(0.6em)

#note("适用场景与核心机制")[
  本手册面向*无显示屏嵌入式 Linux 主机*（如工控机、香橙派、树莓派、Jetson 等）。通过命令行参数 `--no-show-cameras` 关闭全部 OpenCV GUI 窗口，仅保留双摄像头视觉识别、RDLC 下位机串口通信与淘晶驰串口屏驱动，并借助 *`systemd --user` 用户级服务*在用户会话启动后自动拉起 `run_upper.py`。
]

= 显示模式与启动参数说明

上位机默认保留桌面调试友好的配置，无显示屏部署时需显式关闭桌面摄像头预览窗口：

#table(
  columns: (4.3cm, 2.2cm, 10.5cm),
  align: (col, row) => if row == 0 { center + horizon } else if col == 1 { center + horizon } else { left + horizon },
  fill: (col, row) => if row == 0 { rgb("#e9eef5") } else if calc.odd(row) { luma(250) } else { white },
  stroke: 0.5pt + luma(195),
  inset: 6.5pt,
  [*命令行参数*], [*默认值*], [*行为说明*],
  [`--show-cameras` / `--preview`], [开启（`True`）], [弹出双摄像头 OpenCV 预览窗口（`WIN_QR` 与 `WIN_BLOCK`），适合接显示器联调。],
  [`--no-show-cameras` / `--no-preview`], [关闭开关], [关闭双摄像头窗口；若同时未传 `--hdmi`，程序自动进入*纯无头模式*，不调用任何 `cv2.namedWindow` / `imshow` / `waitKey` / `destroyAllWindows`，改以 `5 ms` 短休眠降低 CPU 占用。],
  [`--hdmi` / `--display`], [关闭（`False`）], [开启 HDMI 全屏任务码与夹爪状态看板（`Task & Gripper Status Monitor`）；可与 `--no-fullscreen` 配合使用。],
  [`--no-screen`], [关闭开关], [禁用淘晶驰串口屏直连输出（默认开启，串口 `/dev/ttyS3 @ 115200`）。],
)

#warn("为什么无显示屏主机必须传入 --no-show-cameras？")[
  `upper_machine/main.py` 默认配置 `QT_QPA_PLATFORM=xcb`。当主机没有外接显示器或后台服务未设置 `DISPLAY` 环境变量时，一旦调用 `cv2.namedWindow()`，Qt `xcb` 插件会因无法连接显示服务器而直接触发 `SIGABRT` 崩溃退出。传入 `--no-show-cameras` 后，主循环会完全跳过 OpenCV HighGUI 初始化与窗口绘制，同时支持捕获 `SIGTERM` 信号以实现 `systemctl` 停机时的串口/摄像头安全释放。
]

= 目标主机环境准备

在另一台无显示屏 Linux 主机上按顺序完成以下基础配置。

== 配置串口与摄像头设备权限

非 `root` 用户直接访问 `/dev/video*` 和 `/dev/ttyS*` / `/dev/ttyUSB*` 需要加入对应硬件用户组（若系统串口属主为 `uucp` 组，将 `dialout` 替换为 `uucp`）：

```bash
# 查看摄像头与串口设备所属用户组
ls -l /dev/video* /dev/ttyS* /dev/ttyUSB* 2>/dev/null

# 将当前用户加入 video（摄像头）和 dialout（串口）组
sudo usermod -aG video,dialout $USER
```

执行后*重新登录 SSH 或重启一次主机*，使 `groups` 中的新用户组权限生效。

#block(breakable: false)[
== 拉取代码与初始化虚拟环境

建议将仓库统一克隆到 `~/Projects/GongChuang`（与服务模板默认路径一致）：

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/Lucky-dog-is-happy/upper_machine.git GongChuang
cd ~/Projects/GongChuang

# 若目标主机尚未安装 uv，可先执行：curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```
]

== 修改硬件端口配置与单次无头试跑

根据目标主机实际接线的摄像头节点号和串口号修改 `config.yaml`（如 `camera.qr_camera`、`camera.block_camera`、`serial.port`、`screen_serial.port`），然后以无头参数直接测试一次：

```bash
# 列出当前主机识别到的串口设备
.venv/bin/python run_upper.py --list-ports

# 在无 DISPLAY 的情况下直接试跑（按 Ctrl+C 退出）
.venv/bin/python run_upper.py --no-show-cameras
```

确认终端正常打印 `Camera Preview Windows: DISABLED (--no-show-cameras)`、摄像头成功打开且无报错后，即可进入下一步配置开机自启。

= systemd 服务文件说明

仓库已内置用户级服务模板 `deploy/gongchuang-upper.service`，完整内容如下：

```ini
[Unit]
Description=GongChuang Upper Machine Vision Service (Headless)
# 用户级 systemd 服务：在对应用户的 systemd 会话启动后自动拉起
# 无显示屏主机配合 `sudo loginctl enable-linger <用户名>` 可在开机后无需手动登录自动启动
StartLimitIntervalSec=0

[Service]
Type=simple
# 默认假定仓库位于 ~/Projects/GongChuang；如部署路径不同，请修改 WorkingDirectory 与 ExecStart
WorkingDirectory=%h/Projects/GongChuang
# 关闭 Python 输出缓冲，保证 journalctl --user -u gongchuang-upper -f 实时输出日志
Environment=PYTHONUNBUFFERED=1
# 无显示屏部署显式传入 --no-show-cameras（关闭全部桌面窗口，仅保留双摄识别、下位机串口与串口屏）
# 如需手动指定双启动区标定与分区，可追加: --calib ipm_calibration1.json --zones track_zones1.yaml --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml
# （若已在 config.yaml 的 start_zones 中配置且文件位于工作目录，可省略上述参数自动加载）
ExecStart=%h/Projects/GongChuang/.venv/bin/python %h/Projects/GongChuang/run_upper.py --no-show-cameras

# 上电初期摄像头或串口可能尚未就绪，退出后每 3 秒自动重连启动
Restart=on-failure
RestartSec=3
KillSignal=SIGTERM
TimeoutStopSec=5

[Install]
WantedBy=default.target
```

#block(breakable: false)[
  #table(
    columns: (4.3cm, 12.7cm),
    align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
    fill: (col, row) => if row == 0 { rgb("#e9eef5") } else if calc.odd(row) { luma(250) } else { white },
    stroke: 0.5pt + luma(195),
    inset: 6.5pt,
    [*配置项*], [*设计意图与修改说明*],
    [`%h/Projects/GongChuang`], [`%h` 为 systemd 自动展开的当前用户家目录（兼容任意用户名）。若仓库放在其他目录，需同步修改 `WorkingDirectory` 与 `ExecStart`。],
    [直连 `.venv/bin/python`], [避免开机阶段调用 `uv run` 触发联网检查或受 `PATH` 影响，实现毫秒级离线冷启动。],
    [`PYTHONUNBUFFERED=1`], [禁用 Python 标准输出块缓冲，使 `journalctl` 能实时打印识别日志与串口状态。],
    [`Restart=on-failure` + `RestartSec=3` + `StartLimitIntervalSec=0`], [嵌入式主机上电时 USB 摄像头或串口驱动可能晚于服务 1～3 秒就绪；失败后每隔 3 秒自动重试且不触发次数锁定。],
    [`KillSignal=SIGTERM`], [与 `upper_machine/main.py` 内置的 `SIGTERM` 处理器配合，停机时有序关闭串口与摄像头采集线程。],
  )
]

= 设置开机自启操作流程

== 安装服务文件并重载 systemd

在目标主机的部署用户下执行（无需 `sudo`）：

```bash
mkdir -p ~/.config/systemd/user
cp ~/Projects/GongChuang/deploy/gongchuang-upper.service ~/.config/systemd/user/
systemctl --user daemon-reload
```

== 开启开机自启与用户会话驻留（关键）

```bash
# 1. 设置服务随该用户 systemd 会话自启
systemctl --user enable gongchuang-upper.service

# 2. 无显示屏主机关键步骤：允许该用户在无人登录时，系统开机即自动启动用户会话（user@UID）
sudo loginctl enable-linger $USER

# 3. 立即启动服务验证（不必重启即可查看运行效果）
systemctl --user start gongchuang-upper.service
```

#note("关于“用户启动后再启动”的两种模式区别")[
  - *开启 `enable-linger`（推荐用于比赛/无屏实机）*：开机完成基础引导后，systemd 自动启动该用户的 `user@<UID>.service` 会话，随后立即拉起 `gongchuang-upper.service`，全程无需接显示器、无需人工 SSH 登录。
  - *不开启 `enable-linger`*：系统开机后不会提前启动用户会话；只有当该用户通过串口终端、SSH 或自动登录进入会话后，才会启动 `gongchuang-upper.service`。若需关闭驻留，可执行 `sudo loginctl disable-linger $USER`。
]

== 验证运行状态与重启测试

```bash
# 检查服务是否为 active (running)
systemctl --user status gongchuang-upper.service

# 实时追踪上位机输出日志（按 Ctrl+C 退出查看，不影响后台服务运行）
journalctl --user -u gongchuang-upper.service -f

# 确认 linger 已启用（输出应包含 Linger=yes）
loginctl show-user $USER -p Linger
```

确认无误后执行 `sudo reboot` 重启主机。重新上电等待约 10～20 秒，通过 SSH 登录后再次运行 `systemctl --user status gongchuang-upper.service`，确认进程已自动运行。

= 日常运维与常见故障排查

== 常用服务管理命令

```bash
# 启动 / 停止 / 重启服务
systemctl --user start gongchuang-upper.service
systemctl --user stop gongchuang-upper.service
systemctl --user restart gongchuang-upper.service

# 取消开机自启
systemctl --user disable gongchuang-upper.service

# 查看最近 100 行日志 / 本次开机以来的全部日志
journalctl --user -u gongchuang-upper.service -n 100 --no-pager
journalctl --user -u gongchuang-upper.service -b
```

== 更新代码或修改配置后的生效流程

1. 若仅更新代码或修改了 `config.yaml`：
   ```bash
   cd ~/Projects/GongChuang && git pull
   systemctl --user restart gongchuang-upper.service
   ```
2. 若修改了 `deploy/gongchuang-upper.service`（例如追加 `--calib` / `--zones` 参数）：
   ```bash
   cp ~/Projects/GongChuang/deploy/gongchuang-upper.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user restart gongchuang-upper.service
   ```

== 常见故障排查表

#table(
  columns: (4.4cm, 5.2cm, 7.4cm),
  align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
  fill: (col, row) => if row == 0 { rgb("#e9eef5") } else if calc.odd(row) { luma(250) } else { white },
  stroke: 0.5pt + luma(195),
  inset: 6.5pt,
  [*现象 / 报错信息*], [*常见原因*], [*排查与解决方法*],
  [`qt.qpa.xcb: could not connect to display`], [启动命令漏传 `--no-show-cameras`，或 `config.yaml` 未关闭而直接启动 GUI。], [确认 `ExecStart` 末尾包含 `--no-show-cameras`，然后重载并重启服务。],
  [`Cannot open QR/block camera` 或反复重启], [当前用户不在 `video` 组、设备号与 `config.yaml` 不符，或 USB 相机上电枚举慢。], [执行 `sudo usermod -aG video $USER` 并重新登录；检查 `ls /dev/video*` 与 `config.yaml` 映射是否一致。],
  [`Permission denied: '/dev/ttyS1'`], [当前用户缺少串口读写权限。], [执行 `sudo usermod -aG dialout $USER`（Arch/部分系统为 `uucp`）后重启或重新登录。],
  [开机未自动启动，SSH 登录后才启动], [未开启用户 `linger`，导致无人登录时 `user@UID` 未运行。], [执行 `sudo loginctl enable-linger $USER`，并用 `loginctl show-user $USER -p Linger` 确认为 `yes`。],
  [`systemctl --user` 提示 `Failed to connect to bus`], [通过 `su` 切换用户导致缺少 `XDG_RUNTIME_DIR` 或未走 PAM 登录。], [直接使用目标用户的 SSH 登录，或在目标用户会话下先确认 `echo $XDG_RUNTIME_DIR` 非空。],
)
