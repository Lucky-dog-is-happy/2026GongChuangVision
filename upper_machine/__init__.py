"""上位机核心功能包（upper_machine）。

功能说明:
    整合工创赛智能搬运机器人上位机所需的全部模块：
    - `camera`: 多线程非阻塞摄像头读取封装
    - `config`: 颜色映射、HSV 阈值及核心数据结构（BlockInfo/RingInfo/TaskCode）
    - `detection`: 彩色物块检测与黑色圆环检测
    - `digit`: 圆环内数字 1/2/3 分类与全局无冲突匹配
    - `obstacle`: 黑色圆柱障碍物检测、IPM 俯视投影与赛道分区查找
    - `qr_code`: WeChat 二维码识别与 12 位任务码解析
    - `comm` / `serial_comm`: RDLC 串口协议编解码与上下位机指令收发
    - `display` / `status_display`: 调试画面叠加绘制与全屏任务状态监视器
    - `yaml_config`: 零依赖 YAML 配置解析器
    - `main`: 主循环与多模式状态机调度

使用示例:
    >>> import upper_machine
    >>> print(upper_machine.__version__)
    1.0.0
    >>> from upper_machine.main import main
    >>> # main(["--no-serial", "--no-qr"])  # 启动单目无串口测试模式
"""

# __version__: 上位机软件版本号
__version__ = "1.0.0"
