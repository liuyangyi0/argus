#!/bin/bash
set -e

# Add NVIDIA container toolkit repo using signed-by keyring
distribution=$(. /etc/os-release; echo "${ID}${VERSION_ID}")
echo "Distribution: ${distribution}"

mkdir -p /usr/share/keyrings
wget -qO - https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
wget -qO - "https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list" \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update -qq
apt-get install -y nvidia-container-toolkit

# Configure Docker to use nvidia runtime
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

echo "NVIDIA_CONTAINER_TOOLKIT_DONE"
