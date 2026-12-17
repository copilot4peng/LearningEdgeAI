import torch
from torch.utils.data import DataLoader, Dataset


class Tiles(Dataset):
    def __len__(self) -> int:
        return 5

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return torch.full((3, 8, 8), float(i)), i % 2  # 用像素编码样本号


if __name__ == "__main__":
    gpu = torch.cuda.is_available()
    loader = DataLoader(Tiles(), batch_size=2, shuffle=True, pin_memory=gpu,
                        num_workers=0, generator=torch.Generator().manual_seed(42))
    ids = []
    for x, y in loader:
        ids.extend(x[:, 0, 0, 0].tolist())
        print("批次", x.shape, y.tolist())
        x, y = [t.to("cuda" if gpu else "cpu", non_blocking=gpu) for t in (x, y)]
    print("读取顺序", ids)
    assert sorted(ids) == list(range(5))
