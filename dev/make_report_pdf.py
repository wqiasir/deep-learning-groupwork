# -*- coding: utf-8 -*-
"""把 report.md 渲染为 report.html 并用 Edge 无头模式打印为 report.pdf。

数字从最新一次 self_check 的 评测报告.txt 解析；可视化图内嵌 base64。
用法：python dev/make_report_pdf.py
"""
import base64
import html
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = ROOT / '24050932吕展颜'
ASSETS = Path(__file__).resolve().parent / 'report_assets_ex3'
EDGE = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'


def latest_eval_report():
    candidates = sorted((ROOT / 'outputs' / '自测结果').glob('*/评测报告.txt'))
    if not candidates:
        raise SystemExit('未找到评测报告')
    return candidates[-1]


def parse_eval(text):
    def grab(pattern, default='—'):
        match = re.search(pattern, text)
        return match.group(1).strip() if match else default
    return {
        'count': grab(r'测试图像对数：(\d+)'),
        'psnr': grab(r'PSNR：([0-9.]+)'),
        'ssim': grab(r'SSIM：([0-9.]+)'),
        'mse': grab(r'MSE：([0-9.]+)'),
        'mae': grab(r'MAE：([0-9.]+)'),
        'copy_psnr': grab(r'直接复制源图（参考）：PSNR ([0-9.]+)'),
        'copy_ssim': grab(r'直接复制源图（参考）：PSNR [0-9.]+ dB，SSIM ([0-9.]+)'),
        'model_bytes': grab(r'模型相关文件：(\d+)'),
        'load_s': grab(r'模型导入及加载：([0-9.]+)'),
        'pair_s': grab(r'预测平均每对：([0-9.]+)'),
        'total_s': grab(r'预测总耗时：([0-9.]+)'),
        'python': grab(r'Python：([^，]+)'),
        'torch': grab(r'PyTorch：([0-9.+a-z]+)'),
    }


def inline(text):
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    return text


def md_to_html(markdown):
    lines = markdown.splitlines()
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('```'):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith('```'):
                block.append(lines[i])
                i += 1
            i += 1
            out.append('<pre>' + html.escape('\n'.join(block)) + '</pre>')
            continue
        if line.startswith('#'):
            level = len(line) - len(line.lstrip('#'))
            out.append(f'<h{level}>{inline(line.lstrip("#").strip())}</h{level}>')
            i += 1
            continue
        if line.strip().startswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|[\s:|-]+\|', lines[i + 1]):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append([cell.strip() for cell in lines[i].strip().strip('|').split('|')])
                i += 1
            body = rows[2:]
            table = ['<table><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in rows[0]) + '</tr>']
            for row in body:
                table.append('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in row) + '</tr>')
            table.append('</table>')
            out.append(''.join(table))
            continue
        if line.strip().startswith('- '):
            items = []
            while i < len(lines) and lines[i].strip().startswith('- '):
                items.append(lines[i].strip()[2:])
                i += 1
            out.append('<ul>' + ''.join(f'<li>{inline(item)}</li>' for item in items) + '</ul>')
            continue
        if not line.strip():
            i += 1
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '```', '|', '- ')):
            paragraph.append(lines[i])
            i += 1
        out.append('<p>' + inline(' '.join(paragraph)) + '</p>')
    return '\n'.join(out)


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def main():
    report_text = latest_eval_report().read_text(encoding='utf-8')
    numbers = parse_eval(report_text)
    markdown = (SUBMIT / 'report.md').read_text(encoding='utf-8')

    eval_table = f"""<table>
<tr><th>指标</th><th>模型（提交的最终模型）</th><th>直接复制源图（参考）</th></tr>
<tr><td>PSNR（dB，越大越好）</td><td><b>{numbers['psnr']}</b></td><td>{numbers['copy_psnr']}</td></tr>
<tr><td>SSIM（越大越好）</td><td><b>{numbers['ssim']}</b></td><td>{numbers['copy_ssim']}</td></tr>
<tr><td>MSE（越小越好）</td><td>{numbers['mse']}</td><td>—</td></tr>
<tr><td>MAE（越小越好）</td><td>{numbers['mae']}</td><td>—</td></tr>
<tr><td>测试图像对数</td><td>{numbers['count']}</td><td>同左</td></tr>
<tr><td>模型相关文件字节数（上限 1 GB）</td><td>{int(numbers['model_bytes']):,}</td><td>—</td></tr>
<tr><td>模型导入及加载（上限 10 s）</td><td>{numbers['load_s']} s</td><td>—</td></tr>
<tr><td>预测平均每对（上限 60 s）</td><td>{numbers['pair_s']} s</td><td>—</td></tr>
<tr><td>预测总耗时</td><td>{numbers['total_s']} s</td><td>—</td></tr>
</table>
<p>评测环境：Python {numbers['python']}，PyTorch {numbers['torch']}，CPU 单线程，批次大小 8。</p>"""

    figures = f"""<p>图 1 为三阶段训练的验证集渲染 PSNR 曲线（虚线为直接复制源图基线）；图 2 为验证集的「源图 | 真实目标图 | 模型输出（含精修）| 误差热图 | 预测深度」五联对比；图 3 为演示动画的连续帧。</p>
<figure><img src="data:image/png;base64,{b64(ASSETS / 'curves.png')}" alt="训练曲线">
<figcaption>图 1　三阶段训练的验证集渲染 PSNR（阶段 1 深度监督 → 阶段 2 光度微调 → 阶段 3 精修）</figcaption></figure>
<figure><img src="data:image/png;base64,{b64(ASSETS / 'render_grid.png')}" alt="渲染对比">
<figcaption>图 2　验证集五联对比：源图 | 真实目标图 | 模型输出 | 误差热图 | 预测深度（每行一个样本）</figcaption></figure>
<figure><img src="data:image/png;base64,{b64(ASSETS / 'demo_frames.png')}" alt="演示动画帧">
<figcaption>图 3　演示动画 demo.gif 的连续帧（相机沿正弦轨迹平移）</figcaption></figure>"""

    markdown = markdown.replace('<!-- EVAL_NUMBERS -->', eval_table)
    markdown = markdown.replace('<!-- FIGURES -->', figures)
    body = md_to_html(markdown)
    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>单张图像新视角生成 实验报告（24050932 吕展颜）</title>
<style>
 body{{font-family:'Microsoft YaHei',SimSun,serif;max-width:900px;margin:0 auto;line-height:1.75;color:#222;font-size:14px}}
 h1{{font-size:22px;border-bottom:3px solid #2b6cb0;padding-bottom:6px}}
 h2{{font-size:17px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;margin-top:22px}}
 h3{{font-size:15px}}
 table{{border-collapse:collapse;margin:10px auto}}
 td,th{{border:1px solid #999;padding:4px 10px;font-size:13px}}
 th{{background:#e8f0fe}}
 img{{max-width:100%;display:block;margin:8px auto}}
 figure{{margin:14px 0}} figcaption{{text-align:center;color:#555;font-size:12px}}
 pre{{background:#f0f2f5;padding:8px;border-radius:4px;font-size:12px;overflow:auto}}
 code{{background:#f0f2f5;padding:1px 4px;border-radius:3px}}
</style></head><body>
{body}
</body></html>"""
    (SUBMIT / 'report.html').write_text(page, encoding='utf-8')
    pdf = SUBMIT / 'report.pdf'
    subprocess.run([EDGE, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={pdf}', (SUBMIT / 'report.html').as_uri()],
                   check=False, timeout=180)
    print('已生成：', pdf, pdf.stat().st_size if pdf.exists() else 'PDF 生成失败')
    print('使用评测报告：', latest_eval_report())


if __name__ == '__main__':
    main()
