#!/usr/bin/env python3
"""
Package Ego-Tree project for RTX 4060 deployment.

This script creates a self-contained deployment package with:
- All source code
- Configuration files
- Documentation
- Setup scripts
- Test suite

Run with:
    python package_for_4060.py
"""

import shutil
import os
from pathlib import Path
from datetime import datetime
import json


def create_deployment_package():
    """Create deployment package."""
    
    # Package metadata
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    package_name = f"ego-tree-4060-{timestamp}"
    package_dir = Path(f"/tmp/{package_name}")
    
    print(f"Creating deployment package: {package_name}")
    print("=" * 60)
    
    # Clean up old package
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)
    
    # Define files to include
    source_files = [
        "schema.py",
        "tree_manager.py",
        "mem_listener.py",
        "psych_engine.py",
        "ego_core.py",
        "model_config.py",
        "model_utils.py",  # Added for ModelScope support
        "server.py",
        "dashboard.html",
    ]
    
    config_files = [
        "config_4060.json",
        "requirements.txt",
    ]
    
    test_files = [
        "test_4060_quick.py",
        "test_4060_real.py",
    ]
    
    doc_files = [
        "README.md",
        "TEST_4060.md",
    ]
    
    directories = [
        "prompts",
        "tests",
        "training",
    ]
    
    # Copy source files
    print("\n[1/6] Copying source files...")
    for file in source_files:
        src = Path(file)
        if src.exists():
            dst = package_dir / file
            shutil.copy2(src, dst)
            print(f"  ✓ {file}")
    
    # Copy config files
    print("\n[2/6] Copying configuration files...")
    for file in config_files:
        src = Path(file)
        if src.exists():
            dst = package_dir / file
            shutil.copy2(src, dst)
            print(f"  ✓ {file}")
    
    # Copy test files
    print("\n[3/6] Copying test files...")
    for file in test_files:
        src = Path(file)
        if src.exists():
            dst = package_dir / file
            shutil.copy2(src, dst)
            print(f"  ✓ {file}")
    
    # Copy documentation
    print("\n[4/6] Copying documentation...")
    for file in doc_files:
        src = Path(file)
        if src.exists():
            dst = package_dir / file
            shutil.copy2(src, dst)
            print(f"  ✓ {file}")
    
    # Copy directories
    print("\n[5/6] Copying directories...")
    for dir_name in directories:
        src = Path(dir_name)
        if src.exists():
            dst = package_dir / dir_name
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            print(f"  ✓ {dir_name}/")
    
    # Create setup script
    print("\n[6/6] Creating setup scripts...")
    
    # Linux/Mac setup script
    setup_sh = package_dir / "setup.sh"
    setup_sh.write_text("""#!/bin/bash
# Ego-Tree Setup Script for RTX 4060

set -e

echo "===================================================="
echo "  Ego-Tree RTX 4060 Setup"
echo "===================================================="

# Check Python version
echo ""
echo "[1/5] Checking Python version..."
python3 --version || { echo "Error: Python 3 not found"; exit 1; }

# Create virtual environment
echo ""
echo "[2/5] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo ""
echo "[3/5] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Verify GPU
echo ""
echo "[4/5] Verifying GPU..."
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" || echo "Warning: CUDA not available"

# Run quick test
echo ""
echo "[5/5] Running quick test..."
python3 test_4060_quick.py

echo ""
echo "===================================================="
echo "  Setup Complete!"
echo "===================================================="
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Start server: python server.py --config config_4060.json"
echo "  3. Open dashboard: open dashboard.html"
echo ""
""")
    setup_sh.chmod(0o755)
    print(f"  ✓ setup.sh")
    
    # Windows setup script
    setup_bat = package_dir / "setup.bat"
    setup_bat.write_text("""@echo off
REM Ego-Tree Setup Script for RTX 4060

echo ====================================================
echo   Ego-Tree RTX 4060 Setup
echo ====================================================

REM Check Python
echo.
echo [1/5] Checking Python version...
python --version || (echo Error: Python not found & exit /b 1)

REM Create venv
echo.
echo [2/5] Creating virtual environment...
python -m venv venv
call venv\\Scripts\\activate.bat

REM Install deps
echo.
echo [3/5] Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt

REM Verify GPU
echo.
echo [4/5] Verifying GPU...
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

REM Test
echo.
echo [5/5] Running quick test...
python test_4060_quick.py

echo.
echo ====================================================
echo   Setup Complete!
echo ====================================================
echo.
echo Next steps:
echo   1. Activate: venv\\Scripts\\activate.bat
echo   2. Start: python server.py --config config_4060.json
echo   3. Dashboard: start dashboard.html
echo.
pause
""")
    print(f"  ✓ setup.bat")
    
    # Create QuickStart guide
    quickstart = package_dir / "QUICKSTART.md"
    quickstart.write_text("""# Ego-Tree RTX 4060 快速开始

## 一键安装（推荐）

### Linux/Mac
```bash
chmod +x setup.sh
./setup.sh
```

### Windows
```cmd
setup.bat
```

---

## 手动安装

### 1. 创建虚拟环境
```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\\Scripts\\activate.bat  # Windows
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 测试
```bash
# 快速测试（Mock模型）
python test_4060_quick.py

# 真实GPU测试（需修改 USE_REAL_MODELS=True）
python test_4060_quick.py
```

### 4. 启动服务器
```bash
python server.py --config config_4060.json
```

### 5. 打开仪表板
浏览器打开 `dashboard.html`

---

## 配置说明

**config_4060.json** - RTX 4060 优化配置
- Reflex: Qwen3-0.6B (~0.5 GB VRAM)
- Retriever: Qwen3-4B (~2.8 GB VRAM)
- Speaker: Qwen3-4B (~2.8 GB VRAM)
- **总计**: ~6.1 GB VRAM

---

## 性能目标

| 指标 | 目标 |
|------|------|
| Bridge延迟 | <500ms |
| 快车道 | <1s |
| 慢车道 | <3s |

---

## 故障排除

### Q: CUDA Out of Memory
**A**: 使用更小模型
```json
{
  "retriever": {"model_name": "Qwen/Qwen3-1.5B"},
  "speaker": {"model_name": "Qwen/Qwen3-1.5B"}
}
```

### Q: 模型下载慢
**A**: 使用镜像加速
```bash
export HF_ENDPOINT=https://hf-mirror.com  # 国内
```

### Q: 找不到GPU
**A**: 检查驱动
```bash
nvidia-smi
```

---

## 更多文档

- README.md - 项目概述
- TEST_4060.md - 完整测试指南
""")
    print(f"  ✓ QUICKSTART.md")
    
    # Create archive
    print("\nCreating archive...")
    archive_path = Path(f"/tmp/{package_name}")
    shutil.make_archive(str(archive_path), 'zip', package_dir.parent, package_dir.name)
    
    # Get package size
    archive_file = Path(f"{archive_path}.zip")
    size_mb = archive_file.stat().st_size / (1024 * 1024)
    
    print("\n" + "=" * 60)
    print("✅ Package created successfully!")
    print("=" * 60)
    print(f"Archive: {archive_file}")
    print(f"Size: {size_mb:.2f} MB")
    print(f"Contents: {len(list(package_dir.rglob('*')))} files")
    
    # Create checksum
    import hashlib
    sha256 = hashlib.sha256()
    with open(archive_file, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    
    checksum_file = archive_file.with_suffix('.zip.sha256')
    checksum_file.write_text(f"{sha256.hexdigest()}  {archive_file.name}\n")
    print(f"SHA256: {checksum_file}")
    
    # Print deployment instructions
    print("\n" + "=" * 60)
    print("部署步骤:")
    print("=" * 60)
    print(f"1. 复制到目标机器:")
    print(f"   scp {archive_file} user@4060-machine:~/")
    print(f"")
    print(f"2. 解压:")
    print(f"   unzip {archive_file.name}")
    print(f"   cd {package_name}")
    print(f"")
    print(f"3. 运行安装:")
    print(f"   ./setup.sh  # Linux/Mac")
    print(f"   setup.bat   # Windows")
    print("=" * 60)
    
    return archive_file


if __name__ == "__main__":
    try:
        archive = create_deployment_package()
        print(f"\n✨ Done! Package ready: {archive}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
