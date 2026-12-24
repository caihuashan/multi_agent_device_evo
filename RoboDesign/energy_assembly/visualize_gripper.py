"""Render a presentation schematic, not a physics replay. Requires Pillow, Noto CJK and ffmpeg."""

import math
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUTPUT = Path(__file__).parent / 'gripper_demo'
INK, MUTED, STEEL = '#132b42', '#48627a', '#aac0ce'
AMBER, TEAL = '#ad4908', '#00776e'
LEAD = 4


@lru_cache(None)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc', size, index=2)


def frame(travel):
    image = Image.new('RGB', (1600, 900), '#eff4f7')
    draw = ImageDraw.Draw(image)

    def label(horizontal, vertical, text, size, color=INK, bold=False, anchor='mm'):
        draw.text((horizontal, vertical), text, color, font(size, bold), anchor=anchor)

    def box(center, top, width, height, color, radius=5):
        draw.rounded_rectangle((center-width/2, top, center+width/2, top+height), radius, color)

    label(54, 59, '夹爪闭合：从丝杆传动到滑动关节', 46, bold=True, anchor='lm')
    label(1545, 65, '运动学示意   /   非仿真回放', 23, MUTED, anchor='rm')
    for center, color, heading, note in [
        (411, AMBER, '方案示意   /   双向丝杆', '两段螺纹旋向相反，螺母沿导轨相向或背向移动'),
        (1189, TEAL, '当前模型   /   两个 slide 关节', '两指各有 16 mm 行程，图中假设两侧等量移动'),
    ]:
        box(center, 119, 738, 559, 'white', 22)
        label(center, 165, heading, 31, color, True)
        label(center, 211, note, 22, MUTED)
        for height in range(255, 552, 14):
            draw.line((center, height, center, height+6), STEEL, 2)
        box(center, 338, 478, 34, STEEL)
        box(center, 349, 472, 10, '#e7eef3')
        if color == AMBER:
            box(center, 288, 498, 26, '#ffca84')
            for side in (-1, 1):
                for index in range(15):
                    start = center + side*(8 + index*16 + (-travel*4) % 16)
                    draw.line((start, 288, start-side*8, 313), AMBER, 3)
                box(center+side*237, 275, 25, 65, MUTED)
            box(center-286, 269, 78, 64, INK)
            label(center-286, 300, '电机', 21, 'white')
            box(center, 283, 20, 36, INK)
        else:
            label(center, 288, '沿相反方向定义关节正轴', 21, MUTED)
        for side in (-1, 1):
            axis = center + side*(46-travel)*4
            box(axis, 357, 32, 210, INK)
            box(axis, 323, 60, 63, color)
            if color == AMBER:
                box(axis, 277, 60, 55, color)
                label(axis, 301, '螺母', 20, 'white')
            else:
                label(axis, 353, '左' if side < 0 else '右', 20, 'white')
            for offset in (-15, 15):
                draw.ellipse((axis+offset-4, 369, axis+offset+4, 377), fill='white')
            edge = axis-side*16
            draw.line((edge, 469, center+side*70, 469), color, 3)
            draw.polygon([(edge, 469), (edge-side*13, 462), (edge-side*13, 476)], color)
        label(center, 468, f'{84-2*travel:.1f} mm', 24, color, True)
        box(center, 592, 674, 60, '#fff3e4' if color == AMBER else '#e2f5f1', 12)
        caption = (f'示例导程 {LEAD} mm/转   ×   {travel/LEAD:.2f} 转   =   单侧 {travel:.1f} mm'
                   if color == AMBER else f'开口   =   84 mm   −   2 × {travel:.1f} mm   =   {84-2*travel:.1f} mm')
        label(center, 621, caption, 24, color, True)

    box(800, 704, 1516, 159, INK, 22)
    for offset, caption in [(89, '螺纹截面'), (390, '单个网格的凸包')]:
        profile = [(offset, 803)]
        for index in range(5):
            start = offset + index*40
            profile.extend([(start, 775), (start+11, 742), (start+29, 742), (start+40, 775)])
        profile.append((offset+200, 803))
        draw.polygon(profile, '#ffbd72')
        if offset == 390:
            draw.polygon([(offset, 803), (offset, 775), (offset+11, 742), (offset+189, 742),
                          (offset+200, 775), (offset+200, 803)], '#91dcd4')
            draw.line(profile, INK, 2)
        label(offset+100, 828, caption, 20, 'white')
    label(339, 772, '→', 42, 'white')
    label(650, 754, '看得见螺纹，不代表碰撞时能啮合', 31, 'white', True, 'lm')
    label(650, 811, 'MuJoCo 默认按凸包检测网格碰撞，凸包会填平牙槽。', 25, '#d3e1eb', anchor='lm')
    return image


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    frame(8).save(OUTPUT / 'gripper.png')
    command = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '1600x900', '-r', '24', '-i', '-', '-c:v', 'libx264', '-crf', '16',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(OUTPUT / 'gripper.mp4')]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for step in range(240):
            progress = min(1, max(0, (120-abs(step-120)-12)/96))
            encoder.stdin.write(frame(8*(1-math.cos(math.pi*progress))).tobytes())
    if encoder.returncode:
        raise SystemExit(encoder.returncode)
