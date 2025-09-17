# 安装
## Docker安装
参考：https://blog.csdn.net/weixin_44355653/article/details/140267707
```
sudo apt-get update
# 安装docker依赖
sudo apt-get install ca-certificates curl gnupg lsb-release
# 添加docker密钥
curl -fsSL http://mirrors.aliyun.com/docker-ce/linux/ubuntu/gpg | sudo apt-key add -
# 添加阿里云docker软件源
sudo add-apt-repository "deb [arch=amd64] http://mirrors.aliyun.com/docker-ce/linux/ubuntu $(lsb_release -cs) stable"
# 安装docker
apt-get install docker-ce docker-ce-cli containerd.io
# 配置用户组(非必须操作，此操作目的是为了以后执行docker命令时无需输入sudo密码，避免这些重复操作而已。)
sudo usermod -aG docker $USER
sudo reboot
```
验证安装：运行下面的指令后会自动拉取镜像并执行
```
sudo docker run hello-world
```
## nvidia-docker安装
参考：https://zhuanlan.zhihu.com/p/15194336245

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
其他指令：
```
# 查看启动的容器
docker ps
# 查看所有容器
docker ps -a
# 启动容器
docker start {container_name}
# 进入启动的容器
docker exec -it {name} /bin/bash

# 重启服务
sudo systemctl daemon-reload
sudo systemctl restart docker
```
# 配置深度学习环境
1. 拉取[cuda和英伟达镜像](https://hub.docker.com/r/nvidia/cuda/tags)
```
docker pull nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
```
2. 
