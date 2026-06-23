# -*- coding: utf-8 -*-
"""
matplotlib 中文字体配置（共享小工具，learn-pack 教学包通用）。

用法（matplotlib.use("Agg") 之后调用一次）:
    from cjkfont import setup_cjk_font
    setup_cjk_font()
找不到中文字体也不会报错（中文变方框，不影响逻辑）。
"""
import os
import warnings

import matplotlib
import matplotlib.font_manager as fm

_CANDIDATE_FILES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
_CANDIDATE_NAMES = [
    "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei", "Droid Sans Fallback", "AR PL UMing CN",
]


def setup_cjk_font():
    chosen = None
    for path in _CANDIDATE_FILES:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                name = fm.FontProperties(fname=path).get_name()
                if name:
                    chosen = name
                    break
            except Exception:
                continue
    if chosen is None:
        available = set(f.name for f in fm.fontManager.ttflist)
        for name in _CANDIDATE_NAMES:
            if name in available:
                chosen = name
                break
    if chosen is not None:
        matplotlib.rcParams["font.sans-serif"] = [chosen] + list(
            matplotlib.rcParams.get("font.sans-serif", []))
        matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["axes.unicode_minus"] = False
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    return chosen


if __name__ == "__main__":
    print("选中的中文字体:", setup_cjk_font())
