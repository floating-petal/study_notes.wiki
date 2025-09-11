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