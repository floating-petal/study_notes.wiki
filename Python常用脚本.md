# logger
```python
class OtherClass:
    def __init__(self, ...):
        logging.basicConfig(
            level=logging.INFO,  # 设置最低日志等级
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            force=True,
        )
        self.logger = logging.getLogger("logger_name")


```
# HF下载

```python
from typing import List
from huggingface_hub import snapshot_download
from huggingface_hub import login


class HF_Downloader:
    def __init__(self):
        token = "your_hf_tokens"
        login(token=token)

    def download_datasets(self, dataset_name: str, save_dir: str, allow_patterns: List[str] = None) -> None:
        not_finish = True
        try_times = 0
        while not_finish:
            try:
                snapshot_download(
                    repo_id=dataset_name,
                    allow_patterns=allow_patterns,
                    local_dir=save_dir,
                    repo_type="dataset",
                    resume_download=True,
                )
                not_finish = False
            except Exception as e:
                try_times += 1
                print(f"##### 下载遇到错误，开始第{try_times}次重试：{e}")

        print(f"##### 下载完毕 ：），数据集保存至: {save_dir}")
        

if __name__ == "__main__":
    hd = HF_Downloader()
    dataset_name = "your_dataset_names"
    allow_patterns = ["validation/*"]
    save_dir = "xxxx"
    save_name = "xxxx"
    hd.download_datasets(dataset_name, f"{save_dir}/{save_name}", allow_patterns)
```
# 文件读取
```python
import json
import pandas as pd

class FileReader:
    """文件读取工具类"""

    @staticmethod
    def read_json(file_path, encoding="utf-8"):
        """读取 JSON 文件，返回 Python 对象"""
        with open(file_path, 'r', encoding=encoding) as f:
            return json.load(f)

    @staticmethod
    def read_txt(file_path, encoding="utf-8"):
        """读取 TXT 文件，返回行列表"""
        with open(file_path, 'r', encoding=encoding) as f:
            return f.readlines()

    @staticmethod
    def read_csv(file_path, encoding="utf-8"):
        """读取 CSV 文件，返回 Pandas DataFrame"""
        return pd.read_csv(file_path, encoding=encoding)

    @staticmethod
    def read_parquet(file_path):
        """读取 Parquet 文件，返回 Pandas DataFrame"""
        return pd.read_parquet(file_path)

    @staticmethod
    def read_excel(file_path, sheet_name=0):
        """读取 Excel 文件，返回 Pandas DataFrame"""
        return pd.read_excel(file_path, sheet_name=sheet_name)
```
