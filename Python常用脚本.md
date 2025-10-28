```python
from pathlib import Path
import json
from typing import Union
import pandas as pd
from tqdm import tqdm
import shutil


class ToolFactory:
    """文件读取工具类"""

    @staticmethod
    def read_json(file_path, encoding="utf-8"):
        """读取 JSON 文件，返回 Python 对象"""
        with open(file_path, "r", encoding=encoding) as f:
            return json.load(f)

    @staticmethod
    def read_txt(file_path, encoding="utf-8"):
        """读取 TXT 文件，返回行列表"""
        with open(file_path, "r", encoding=encoding) as f:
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

    """文件操作工具类"""

    @staticmethod
    def copy_file(
        src_file: Union[str, Path],
        dest_folder: Union[str, Path],
        new_name: str = None,
        verbose: bool = False,
    ) -> None:
        src_file = Path(str(src_file))
        dest_folder = Path(str(dest_folder))
        dest_folder.mkdir(parents=True, exist_ok=True)
        if new_name is None:
            dest_path = dest_folder / src_file.name
        else:
            dest_path = dest_folder / new_name
        if src_file.is_dir():
            shutil.copytree(src_file, dest_path, dirs_exist_ok=True)
        else:
            shutil.copy2(src_file, dest_path)
        if verbose:
            ToolFactory.log_info(
                f"[Tool][INFO] Copy {str(src_file)} to {str(dest_path)}."
            )

    @staticmethod
    def move_file(
        src_file: Union[str, Path],
        dest_folder: Union[str, Path],
        new_name: str = None,
        verbose: bool = False,
    ) -> None:
        src_file = Path(str(src_file))
        dest_folder = Path(str(dest_folder))
        dest_folder.mkdir(parents=True, exist_ok=True)
        if new_name is None:
            dest_path = dest_folder / src_folder.name
        else:
            dest_path = dest_folder / new_name
        shutil.move(str(src_file), str(dest_path))
        if verbose:
            ToolFactory.log_info(
                f"[Tool][INFO] Move {str(src_file)} to {str(dest_path)}."
            )

    @staticmethod
    def run_cmds(commands) -> None:
        try:
            subprocess.run(
                commands,
                shell=True,  # 如果是字符串则用 shell
                stdout=subprocess.DEVNULL,  # 屏蔽标准输出
                stderr=subprocess.DEVNULL,  # 屏蔽错误输出
                check=True,
            )
        except subprocess.CalledProcessError as e:
            ToolFactory.log_info(f"[ERROR] Run{commands}", color="red")

    @staticmethod
    def run_cmds_parallel(cmd_list, max_workers=2):
        """
        并行执行多个命令，并显示进度条
        :param cmd_list: list，命令列表（每个元素是 str 或 list）
        :param max_workers: 最大并行数
        """
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(ToolFactory.run_cmds, cmd) for cmd in cmd_list]
            for _ in tqdm(
                as_completed(futures), total=len(futures), desc="执行进度", unit="任务"
            ):
                pass

    @staticmethod
    def get_gpu_free_memory(duration=5, interval=1):
        """
        获取在指定时间内平均空闲显存最大的 GPU 编号及其平均值
        :param duration: 总采样时间（秒）
        :param interval: 每次采样间隔（秒）
        :return: (best_gpu_index, avg_mem_list)
        """

        def get_gpu_free_memory_once():
            """获取一次 GPU 空闲显存（单位 MB）"""
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True,
                )
                return [int(x.strip()) for x in result.stdout.strip().split("\n")]
            except Exception as e:
                print("获取显存信息失败：", e)
                return None

        samples = []
        start_time = time.time()

        while time.time() - start_time < duration:
            mem = get_gpu_free_memory_once()
            if mem is not None:
                samples.append(mem)
            time.sleep(interval)

        if not samples:
            return None, None

        # 计算每块 GPU 的平均值
        gpu_count = len(samples[0])
        avg_mem = []
        for gpu_idx in range(gpu_count):
            gpu_samples = [sample[gpu_idx] for sample in samples]
            avg_mem.append(sum(gpu_samples) / len(gpu_samples))

        # 找出平均空闲显存最大的 GPU
        # best_gpu = max(range(gpu_count), key=lambda i: avg_mem[i])

        # return best_gpu, avg_mem
        return avg_mem

    @staticmethod
    def log_info(text: str, color: str = "white") -> None:
        colors = {
            "black": "\033[30m",
            "red": "\033[31m",
            "green": "\033[32m",
            "yellow": "\033[33m",
            "blue": "\033[34m",
            "magenta": "\033[35m",
            "cyan": "\033[36m",
            "white": "\033[37m",
            "reset": "\033[0m",
        }

        # 获取颜色代码，默认白色
        color_code = colors.get(color.lower(), colors["white"])
        reset_code = colors["reset"]

        print(f"{color_code}{text}{reset_code}")
```