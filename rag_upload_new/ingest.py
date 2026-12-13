"""命令行入库脚本：python ingest.py [目录]

不带参数时默认导入 data/docs 下的所有文本文件。
"""

import sys
from pathlib import Path

import config
import rag


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else config.DOCS_DIR

    print(f"[1/2] 连接向量库：{config.PERSIST_DIR}")
    try:
        store = rag.get_store()
    except RuntimeError as exc:
        print(f"[x] {exc}")
        return 1

    print(f"[2/2] 导入文档：{target}")
    try:
        total, files = rag.ingest_dir(store, target)
    except FileNotFoundError as exc:
        print(f"[x] {exc}")
        return 1

    for line in files:
        print(f"      - {line}")
    print(f"\n完成：共新增 {total} 个文本块，当前库内共 {rag.count_chunks(store)} 块。")
    if total == 0:
        print("提示：没有新增内容，可能是文档已入库过（相同内容不会重复写入）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
