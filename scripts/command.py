"""Local command surface for the Me Squared Codex skill."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import workspace


def text(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("请填写非空文本")
    return value.strip()


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return n


def parser():
    p = argparse.ArgumentParser(prog="me", description="Me Squared · 本地高清数字人头像重建与多方向 RSI 复核")
    actions = p.add_subparsers(dest="action", required=True)
    info = actions.add_parser("status", help="只读查询新旧工作区的阶段、候选、交付文件")
    info.add_argument("root", type=Path, nargs="?", default=Path("."))
    init = actions.add_parser("init", help="从照片或输入目录创建隔离工作区")
    init.add_argument("root", type=Path)
    init.add_argument("--input", type=Path, default=Path.cwd() / "assets",
                      help="同一个人的照片文件或目录，默认递归读取当前工作目录下的 assets/")
    init.add_argument("--reuse", type=Path, help="链接已有环境、工具与公开权重，强制离线")
    init.add_argument("--from-round", type=Path, help="改用本地可信的 RSI 轮次源码，不继承照片和产物")
    run = actions.add_parser("run", help="执行或续跑已初始化的工作区")
    run.add_argument("root", type=Path)
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--to", help="指定最后一个阶段，例如 photos、feedback、cross_scale 或 report")
    mode.add_argument("--list", action="store_true", help="列出流水线阶段")
    run.add_argument("--offline", action="store_true", help="只使用本地依赖")
    run.add_argument("--cpu", action="store_true", help="强制 Cycles 使用 CPU")
    rsi = actions.add_parser("rsi", help="多方向复测，共享历史最优，同方向连续五轮无明显提升后切换")
    ops = rsi.add_subparsers(dest="op", required=True)
    for name, help_text in (("start", "冻结基线"), ("record", "核验并归档一轮实测"),
                            ("status", "只读查看历史")):
        op = ops.add_parser(name, help=help_text)
        op.add_argument("study", type=Path, help="同一组照片的 RSI 实验目录")
        op.add_argument("--brief", action="store_true", help="仅返回计划、最优版和最近一轮，省略长历史")
        if name == "status":
            continue
        op.add_argument("root", type=Path, help="保存真实候选及复测证据的工作区")
        op.add_argument("--version", type=text, help="指定入围或局部淘汰的版本，默认采用选择器结果")
        if name == "start":
            op.add_argument("--focus", type=text, action="append",
                            help="按顺序指定优化方向，可重复使用。省略时根据基线实测区域安排")
            op.add_argument("--budget", type=positive,
                            help="所有方向合计最多追加的轮数，不含基线。默认不设固定总轮数")
        else:
            op.add_argument("--focus", type=text, help="校验本轮方向是否与当前计划一致")
            op.add_argument("--hypothesis", type=text, required=True, help="本轮假设与实际改动")
            op.add_argument("--veto", type=text, help="人工观察到的退化，记录原因并否决该轮")
    return p


def main():
    args = parser().parse_args()
    try:
        if args.action == "status":
            result = workspace.status(args.root)
        elif args.action == "init":
            result = workspace.init_run(args.root, args.input, args.reuse, args.from_round)
        elif args.action == "run":
            return workspace.launch(args.root, args)
        else:
            import rsi
            result = rsi.execute(args)
            if args.brief:
                result["latest"] = result.pop("history")[-1]
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"me: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
