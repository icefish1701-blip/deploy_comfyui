#!/usr/bin/env python3
"""
更新版 ComfyUI SteadyDancer 工作流部署脚本（2026年3月更新：最新 custom nodes + 模型下载）
用法:
    python deploy_steadydancer_updated.py /path/to/ComfyUI
"""

import os
import sys
import subprocess
import requests
from pathlib import Path
from urllib.parse import urljoin

# Custom nodes（保持原样，更新到最新）
CUSTOM_NODES = {
    "ComfyUI-WanVideoWrapper": {
        "repo": "https://github.com/kijai/ComfyUI-WanVideoWrapper.git",
        "desc": "WanVideo 主节点（SteadyDancer 支持）"
    },
    "ComfyUI-VideoHelperSuite": {
        "repo": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        "desc": "视频加载/合成/预览"
    },
    "ComfyUI-KJNodes": {
        "repo": "https://github.com/kijai/ComfyUI-KJNodes.git",
        "desc": "图像处理、批处理、Get/Set 等实用节点"
    },
}

# 更新后的模型列表和链接（基于核对结果）
MODELS_TO_DOWNLOAD = {
    "SteadyDancer/Wan21_SteadyDancer_fp8_e4m3fn_scaled_KJ.safetensors": "https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/SteadyDancer/Wan21_SteadyDancer_fp8_e4m3fn_scaled_KJ.safetensors",
    "SteadyDancer/Wan21_I2V_SteadyDancer_fp16.safetensors": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/SteadyDancer/Wan21_I2V_SteadyDancer_fp16.safetensors",
    "Wan2_1_VAE_bf16.safetensors": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Wan2_1_VAE_bf16.safetensors",
    "clip_vision_h.safetensors": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors",
    "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors",
    "wholebody/vitpose-b-wholebody.pth": "https://huggingface.co/loreleva/vitpose/resolve/main/wholebody/vitpose-b-wholebody.pth",
    "retinaface_resnet50.pth": "https://huggingface.co/shilongz/FlashFace-SD1.5/resolve/main/retinaface_resnet50.pth",
}

def run_cmd(cmd, cwd=None, check=True):
    print(f"> {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, check=check, text=True)

def install_or_update_custom_nodes(comfy_root: Path):
    # 同原脚本
    custom_nodes_dir = comfy_root / "custom_nodes"
    custom_nodes_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== 步骤 1：安装或更新 Custom Nodes 到最新版 ===\n")

    for name, info in CUSTOM_NODES.items():
        repo_url = info["repo"]
        target_dir = custom_nodes_dir / name

        print(f"\n处理 {name} ...")

        if target_dir.exists():
            print(f"  已存在 → 更新到最新版")
            run_cmd(["git", "-C", str(target_dir), "pull"])
        else:
            print(f"  不存在 → 克隆仓库")
            run_cmd(["git", "clone", repo_url, str(target_dir)])

        req_file = target_dir / "requirements.txt"
        if req_file.is_file():
            print(f"  安装依赖：{req_file}")
            run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req_file)])

    print("\nCustom Nodes 更新完成\n")

def download_if_not_exists(url: str, save_path: Path) -> bool:
    if save_path.exists():
        print(f"已存在，跳过：{save_path.name}")
        return True

    print(f"正在下载：{url}")
    try:
        resp = requests.get(url, stream=True, timeout=30)
        resp.raise_for_status()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print(f"下载完成：{save_path.name}")
        return True
    except Exception as e:
        print(f"下载失败：{url}\n  原因：{e}")
        return False

def download_models(comfy_root: Path):
    print("\n=== 步骤 2：下载更新后的 SteadyDancer / WanVideo 模型 ===\n")

    model_base_dirs = {
        ".safetensors": comfy_root / "models" / "checkpoints",  # 主模型 & LoRA
        "_vae_": comfy_root / "models" / "vae",
        "clip_vision": comfy_root / "models" / "clip_vision",
        ".pth": comfy_root / "models" / "controlnet",  # vitpose & retinaface
        ".pt": comfy_root / "models" / "controlnet",
    }

    downloaded_count = 0
    failed = []

    for model_rel_path, full_url in MODELS_TO_DOWNLOAD.items():
        # 确定存放目录
        for ext, base_dir in model_base_dirs.items():
            if ext in model_rel_path:
                target_dir = base_dir
                break
        else:
            target_dir = comfy_root / "models" / "checkpoints"  # 默认

        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / Path(model_rel_path).name

        if download_if_not_exists(full_url, target_path):
            downloaded_count += 1
        else:
            failed.append((model_rel_path, full_url))

    print(f"\n模型下载总结：成功 {downloaded_count} 个，失败 {len(failed)} 个")
    if failed:
        print("下载失败的模型（请手动下载）：")
        for f, url in failed:
            print(f"  - {f}: {url}")

def main():
    if len(sys.argv) != 2:
        print(f"用法: {sys.argv[0]} /path/to/ComfyUI")
        sys.exit(1)

    comfy_root = Path(sys.argv[1]).resolve()
    if not (comfy_root / "main.py").is_file():
        print("错误：指定的路径似乎不是 ComfyUI 根目录（找不到 main.py）")
        sys.exit(1)

    print(f"ComfyUI 根目录：{comfy_root}")

    install_or_update_custom_nodes(comfy_root)
    download_models(comfy_root)

    print("\n部署完成！建议重启 ComfyUI 以加载最新节点和模型。")

if __name__ == "__main__":
    main()
