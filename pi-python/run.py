#!/usr/bin/env python3
"""直接运行 Pi Python，无需 pip install。

用法：
    python run.py                          # 交互模式
    python run.py "做点什么"               # 单次提示
    python run.py --help                   # 帮助
    python run.py --list-models            # 列出模型
"""

import os
import sys

# 把 packages/ 目录加入 Python 搜索路径，这样就能找到 pi_ai 等包
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages"))

from pi_coding_agent.cli import main

if __name__ == "__main__":
    main()
