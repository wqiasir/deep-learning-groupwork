# -*- coding: utf-8 -*-
"""用 reportlab 把 report.md（含评测数字与可视化图）排版为 report.pdf。

用法：python dev/make_report_pdf2.py
"""
import html
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, ListFlowable, ListItem, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = ROOT / '24050932吕展颜'
ASSETS = Path(__file__).resolve().parent / 'report_assets_ex3'
FONT = 'SimHei'
pdfmetrics.registerFont(TTFont(FONT, 'C:/Windows/Fonts/simhei.ttf'))

STYLES = {
    'h1': ParagraphStyle('h1', fontName=FONT, fontSize=18, leading=26, spaceAfter=10,
                         textColor=colors.HexColor('#1a3f73')),
    'h2': ParagraphStyle('h2', fontName=FONT, fontSize=14, leading=20, spaceBefore=14,
                         spaceAfter=6, textColor=colors.HexColor('#2b6cb0')),
    'h3': ParagraphStyle('h3', fontName=FONT, fontSize=12, leading=17, spaceBefore=10,
                         spaceAfter=4),
    'body': ParagraphStyle('body', fontName=FONT, fontSize=10, leading=16,
                           firstLineIndent=0, spaceAfter=6, alignment=TA_JUSTIFY),
    'li': ParagraphStyle('li', fontName=FONT, fontSize=10, leading=16, spaceAfter=2),
    'cap': ParagraphStyle('cap', fontName=FONT, fontSize=9, leading=13,
                          textColor=colors.HexColor('#555555'), alignment=1, spaceAfter=8),
    'pre': ParagraphStyle('pre', fontName=FONT, fontSize=8.5, leading=12),
}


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
        'count': grab(r'测试图像对数：(\d+)'), 'psnr': grab(r'PSNR：([0-9.]+)'),
        'ssim': grab(r'SSIM：([0-9.]+)'), 'mse': grab(r'MSE：([0-9.]+)'),
        'mae': grab(r'MAE：([0-9.]+)'),
        'copy_psnr': grab(r'直接复制源图（参考）：PSNR ([0-9.]+)'),
        'copy_ssim': grab(r'直接复制源图（参考）：PSNR [0-9.]+ dB，SSIM ([0-9.]+)'),
        'model_bytes': grab(r'模型相关文件：(\d+)'),
        'load_s': grab(r'模型导入及加载：([0-9.]+)'),
        'pair_s': grab(r'预测平均每对：([0-9.]+)'),
        'total_s': grab(r'预测总耗时：([0-9.]+)'),
        'python': grab(r'Python：([^，]+)'), 'torch': grab(r'PyTorch：([0-9.+a-z]+)'),
    }


def rich(text):
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'<font face="Courier">\1</font>', text)
    return text


def image_flowable(path, caption, width=170 * mm):
    with PILImage.open(path) as image:
        w, h = image.size
    height = width * h / w
    if height > 235 * mm:
        height = 235 * mm
        width = height * w / h
    return [Image(str(path), width=width, height=height), Paragraph(caption, STYLES['cap'])]


def build_flow(markdown, numbers):
    flow = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('```'):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith('```'):
                block.append(lines[i])
                i += 1
            i += 1
            flow.append(Preformatted('\n'.join(block), STYLES['pre']))
            flow.append(Spacer(1, 4))
            continue
        if line.startswith('#'):
            level = len(line) - len(line.lstrip('#'))
            if level == 1:
                style = STYLES['h1']
            elif level == 2:
                style = STYLES['h2']
            else:
                style = STYLES['h3']
            flow.append(Paragraph(rich(line.lstrip('#').strip()), style))
            i += 1
            continue
        if line.strip() == '{{FIG1}}':
            flow += image_flowable(ASSETS / 'curves.png',
                                   '图 1　三阶段训练的验证集渲染 PSNR（虚线为直接复制源图基线）')
            i += 1
            continue
        if line.strip() == '{{FIG2}}':
            flow += image_flowable(ASSETS / 'render_grid.png',
                                   '图 2　验证集五联对比：源图 | 真实目标图像 | 模型输出 | 误差热图 | 预测深度')
            i += 1
            continue
        if line.strip() == '{{FIG3}}':
            flow += image_flowable(ASSETS / 'demo_frames.png',
                                   '图 3　演示动画 demo.gif 的连续帧（相机沿正弦轨迹平移）')
            i += 1
            continue
        if line.strip().startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append([cell.strip() for cell in lines[i].strip().strip('|').split('|')])
                i += 1
            body = rows[2:] if len(rows) > 1 else rows
            table_data = [[Paragraph(rich(c), STYLES['li']) for c in rows[0]]]
            table_data += [[Paragraph(rich(c), STYLES['li']) for c in row] for row in body]
            table = Table(table_data, hAlign='CENTER')
            table.setStyle(TableStyle([
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#888888')),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8f0fe')),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))
            flow.append(table)
            flow.append(Spacer(1, 6))
            continue
        if line.strip().startswith('- '):
            items = []
            while i < len(lines) and lines[i].strip().startswith('- '):
                items.append(Paragraph(rich(lines[i].strip()[2:]), STYLES['li']))
                i += 1
            flow.append(ListFlowable([ListItem(item) for item in items],
                                     bulletType='bullet', start='•'))
            continue
        if not line.strip():
            i += 1
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '```', '|', '- ')):
            paragraph.append(lines[i])
            i += 1
        flow.append(Paragraph(rich(' '.join(paragraph)), STYLES['body']))
    return flow


def main():
    numbers = parse_eval(latest_eval_report().read_text(encoding='utf-8'))
    markdown = (ROOT / 'dev' / 'ckpt' / 'report.md').read_text(encoding='utf-8')
    eval_table = f"""| 指标 | 模型（提交的最终模型） | 直接复制源图（参考） |
|---|---|---|
| PSNR（dB，越大越好） | **{numbers['psnr']}** | {numbers['copy_psnr']} |
| SSIM（越大越好） | **{numbers['ssim']}** | {numbers['copy_ssim']} |
| MSE（越小越好） | {numbers['mse']} | — |
| MAE（越小越好） | {numbers['mae']} | — |
| 测试图像对数 | {numbers['count']} | 同左 |
| 模型相关文件字节数（上限 1 GB） | {int(numbers['model_bytes']):,} | — |
| 模型导入及加载（上限 10 s） | {numbers['load_s']} s | — |
| 预测平均每对（上限 60 s） | {numbers['pair_s']} s | — |
| 预测总耗时 | {numbers['total_s']} s | — |

评测环境：Python {numbers['python']}，PyTorch {numbers['torch']}，CPU 单线程，批次大小 8。"""
    markdown = markdown.replace('<!-- EVAL_NUMBERS -->', eval_table)
    markdown = markdown.replace('<!-- FIGURES -->',
                                '{{FIG1}}\n\n{{FIG2}}\n\n{{FIG3}}')

    pdf = SUBMIT / 'report.pdf'
    document = SimpleDocTemplate(str(pdf), pagesize=A4, topMargin=18 * mm, bottomMargin=18 * mm,
                                 leftMargin=20 * mm, rightMargin=20 * mm,
                                 title='单张图像新视角生成实验报告（24050932 吕展颜）')
    document.build(build_flow(markdown, numbers))
    print('已生成：', pdf, f'{pdf.stat().st_size:,} 字节')
    print('使用评测报告：', latest_eval_report())


if __name__ == '__main__':
    main()
