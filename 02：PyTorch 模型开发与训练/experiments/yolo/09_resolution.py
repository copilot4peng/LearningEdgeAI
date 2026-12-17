from math import isclose


def project(w: int, h: int, side: int) -> None:
    if min(w, h, side) <= 0 or side % 32:
        raise ValueError("要求正尺寸，方形边长按 32 对齐")
    r = min(side/w, side/h)
    nw, nh = round(w*r), round(h*r)
    dx, dy = (side-nw)//2, (side-nh)//2
    rx, ry = nw/w, nh/h  # 保留实际取整后的缩放比
    u, v = w/2 * rx + dx, h/2 * ry + dy
    assert isclose((u-dx)/rx, w/2) and isclose((v-dy)/ry, h/2)
    points = sum((side//s)**2 for s in (8, 16, 32))
    print(side, "左上边距", dx, dy, "目标宽", round(12*rx, 2),
          "位置数", points, "填充占比", f"{1-nw*nh/side**2:.1%}")


for size in (320, 640, 960):
    project(1920, 1080, size)
