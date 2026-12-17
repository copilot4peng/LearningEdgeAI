from itertools import product


def starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= 0 or not 0 <= overlap < tile:
        raise ValueError("尺寸或重叠不合法")
    last = max(length-tile, 0)
    return sorted(set(range(0, last+1, tile-overlap)) | {last})


xs = starts(1920, 640, 128)
ys = starts(1080, 640, 128)
tiles = list(product(xs, ys))
target = (620, 510, 650, 540)
a, b, c, d = target
for x, y in tiles:
    if x <= a and c <= x+640 and y <= b and d <= y+640:
        local = (a-x, b-y, c-x, d-y)
        print("完整覆盖，原点与局部框", (x, y), local)
print("切片数", len(tiles), "起点", xs, ys)
for side in (4, 40):
    print("偏一像素", side, (side-1)/(side+1))
