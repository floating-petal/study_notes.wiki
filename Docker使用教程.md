# 安装
验证安装：运行下面的指令后会自动拉取镜像并执行
```
sudo docker run hello-world
```
# 安装nvidia-docker
1. 前往官方安装文档查看最新版本号：https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
2. 前往github下载对应的安装文件(在网页端下载，不可使用wget)：https://github.com/NVIDIA/libnvidia-container/tree/gh-pages/stable/deb/amd64
```
libnvidia-container1.17.8-1_amd64.deb           # 基础库包，提供了最基本的功能，其他包都依赖于它
libnvidia-container-tools_1.17.8-1_amd64.deb      # 基础工具包，依赖于 libnvidia-container1
nvidia-container-toolkit-base_1.17.8-1_amd64.deb  # 基础组件包，依赖于前面的包
nvidia-container-toolkit_1.17.8-1_amd64.deb       # 主要的工具包，依赖于以上所有包
libnvidia-container1-dbg_1.17.8-1_amd64.deb       # 调试符号包，只在调试问题时使用
libnvidia-container-dev_1.17.8-1_amd64.deb        # 开发包，只在进行开发时使用
```
3. 执行安装命令：
```
sudo dpkg -i libnvidia-container1_1.17.8-1_amd64.deb
sudo dpkg -i libnvidia-container-tools_1.17.8-1_amd64.deb
sudo dpkg -i nvidia-container-toolkit-base_1.17.8-1_amd64.deb
sudo dpkg -i nvidia-container-toolkit_1.17.8-1_amd64.deb
```
4. 查看NVIDIA Container Toolkit的版本以验证是否安装成功
```
nvidia-ctk --version
```
5. 设置Docker默认使用NVIDIA runtime
```
sudo nvidia-ctk runtime configure --runtime=docker
```
6. 重启docker
```
sudo systemctl restart docker
```