#!/bin/bash

# 激活conda环境
source /data/anaconda3/etc/profile.d/conda.sh
conda activate medicalAgent

# 设置环境变量
cd /home/chenzhilong/medical-diagnosis-assistant
export PYTHONPATH="/home/chenzhilong/medical-diagnosis-assistant/src:\$PYTHONPATH"

# 检查API密钥
if grep -q "your_api_key_here" .env; then
    echo "========================================"
    echo "⚠️  错误: 请先配置API密钥！"
    echo "========================================"
    echo ""
    echo "请编辑 .env 文件，设置您的 Anthropic API Key:"
    echo "  ANTHROPIC_API_KEY=your_actual_api_key_here"
    echo ""
    echo "编辑命令: nano .env"
    echo "或者: vi .env"
    echo ""
    exit 1
fi

# 运行程序
echo "=== 启动医疗诊断助手 ==="
echo ""
python -m src.main
