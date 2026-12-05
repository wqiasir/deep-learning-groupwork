# -*- coding: utf-8 -*-
"""统计 report.md 正文中文字数（不含代码块、表格、参考文献）。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
text = (ROOT / 'dev' / 'ckpt' / 'report.md').read_text(encoding='utf-8')
lines = text.splitlines()
body, in_code = [], False
for line in lines:
    if line.startswith('```'):
        in_code = not in_code
        continue
    if in_code:
        continue
    if line.strip().startswith('|'):
        continue
    body.append(line)
body_text = '\n'.join(body)
ref_index = body_text.find('## 8. 参考文献')
if ref_index > 0:
    body_text = body_text[:ref_index]
cjk = len(re.findall(r'[\u4e00-\u9fff]', body_text))
print('正文中文字符数（不含代码/表格/参考文献）：', cjk)
