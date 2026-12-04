"""统一评测设置。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'depth_data'
VERSION = 'single-image-view-evaluation-v2'
BATCH_SIZE = 8
CPU_THREADS = 1
STARTUP_LIMIT_SECONDS = 120.0

# 模型规模与运行时间上限，与 README 一致；1 GB = 1,000,000,000 字节。
MAX_PARAMETERS = None           # 保留接口兼容；参数量不参与超限判断
MAX_MODEL_BYTES = 1_000_000_000   # 评测时复制的模型相关文件总字节数
LOAD_LIMIT_SECONDS = 10.0        # 导入 model.py、创建对象与 load_model
PER_PAIR_LIMIT_SECONDS = 60.0     # 平均每对图像的 predict 耗时

MODEL_FILES = ('model.py', 'model.pt')
# 材料文件名支持通配符。
MATERIAL_FILES = ('model.py', 'model.pt', 'train.py', 'train.log', 'report.pdf', '评测报告.txt',
                  'source.png', 'demo.gif', 'demo_camera.json', 'members.json', 'videos/*.mp4')
# 以下文件和目录不复制到评测目录，也不计入模型相关文件大小。
NON_MODEL_NAMES = ('train.log', 'report.pdf', '评测报告.txt', 'source.png', 'demo.gif', 'demo_camera.json',
                   'members.json', 'videos', '__pycache__', '.git', '.venv', 'venv', 'outputs', 'depth_data',
                   'submissions', 'grading', '.DS_Store')
# 在本文件夹中直接自测时，课程提供的文件同样不计入。
COURSE_FILES = ('README.md', 'requirements.txt', 'members.example.json', 'download_data.py',
                'data_tools.py', 'self_check.py', 'make_demo.py', '.gitignore')
