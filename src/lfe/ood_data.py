"""准备 SVHN 外部查询底图。下载、转换都在项目 data_all/SVHN 中完成。"""

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_all" / "SVHN"
URL = ("https://huggingface.co/datasets/ufldl-stanford/svhn/"
       "resolve/main/cropped_digits/test-00000-of-00001.parquet")
SHA256 = "d192ecc88ace148c87b907b11c7372647d09f3552ecf937021d8336be2efdbde"


def prepare():
    import pyarrow.parquet as pq
    import requests

    DATA.mkdir(parents=True, exist_ok=True)
    parquet = DATA / "test.parquet"
    if not parquet.exists() or hashlib.sha256(parquet.read_bytes()).hexdigest() != SHA256:
        tmp = DATA / "test.part"
        with requests.get(URL, stream=True, timeout=(20, 60)) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for block in response.iter_content(1024 * 1024):
                    f.write(block)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256:
            raise ValueError("SVHN 文件校验失败")
        tmp.replace(parquet)

    # 仅解码原始 RGB 像素。SVHN 原生就是 32×32，无需缩放和补颜色通道。
    table = pq.read_table(parquet, columns=["image"])
    images = np.empty((len(table), 32, 32, 3), dtype=np.uint8)
    for i, record in enumerate(table["image"]):
        with Image.open(io.BytesIO(record.as_py()["bytes"])) as image:
            images[i] = np.asarray(image.convert("RGB"))
    assert len(images) == 26032
    np.save(DATA / "test_images.npy", images)
    print(f"SVHN: {len(images)} images -> {DATA}", flush=True)


if __name__ == "__main__":
    prepare()
