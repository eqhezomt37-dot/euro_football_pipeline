"""只搬运受信上游完整导出到新临时文件；校验/原子发布由 cloud_scheduler --fifa-only 统一负责。"""
import os
from pathlib import Path
import sys
from urllib.request import urlopen


def stage_fifa_csv(source, output):
    """只接受显式 HTTPS 或已挂载的绝对路径；不在预测机重建球队归属、不写业务库。"""
    if source.startswith("https://"):
        stream = urlopen(source, timeout=15)
    else:
        path = Path(source)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("需指定可信的 HTTPS 完整导出或本机绝对文件路径")
        stream = path.open("rb")
    with stream:
        if hasattr(stream, "geturl") and not stream.geturl().startswith("https://"):
            raise ValueError("不接受非 HTTPS 的重定向")
        expected = stream.headers.get("Content-Length") if hasattr(stream, "headers") else None
        size = 0
        with Path(output).open("xb") as out:
            while chunk := stream.read(64 * 1024):
                size += len(chunk)
                if size > 32 * 1024 * 1024:
                    raise ValueError("FIFA 完整导出超过 32 MiB")
                out.write(chunk)
        if not size or (expected is not None and size != int(expected)):
            raise ValueError("FIFA 内容为空或传输截断")


if __name__ == "__main__":
    stage_fifa_csv(os.environ["CLOUD_FIFA_SYNC_SOURCE"].strip(), sys.argv[1])
