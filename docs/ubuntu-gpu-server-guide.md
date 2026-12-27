# Ubuntu 深度学习服务器配置与使用操作手册

**适用环境**：Ubuntu Desktop 26.04.1（宿主机） / NVIDIA RTX 4090 / Docker Engine + NVIDIA Container Toolkit / VS Code Remote  
**架构方案**：宿主机统一维护网络、SSH 远程访问、显卡驱动与 Docker 基础镜像；每位成员拥有独立的 Linux 账号与长期运行的专属容器（如 `alice-torch`），在容器内通过 `venv` 隔离各自项目的 Python 与 PyTorch 环境，不使用 Conda。

> 💡 **【阅读说明】** 全文以示例管理员账号 `alice`、示例内网 IP `10.0.10.100` 为完整演示案例（文中涉及的用户名、IP 地址、网关、网络名称均已脱敏为示例占位符）。凡是需要**其他成员**或**不同项目**根据实际情况修改的参数（如用户名、容器名、IP 地址、项目目录、PyTorch/CUDA 版本），均已用 **`💡【个性化调整】`** 醒目标注。

---

## 目录

- [一、 目录结构与数据挂载规范](#一-目录结构与数据挂载规范)
- [二、 宿主机基础环境与网络准备](#二-宿主机基础环境与网络准备)
- [三、 配置用户权限与 SSH 密钥远程连接](#三-配置用户权限与-ssh-密钥远程连接)
- [四、 安装 NVIDIA 驱动、Docker 与 CUDA 容器环境](#四-安装-nvidia-驱动docker-与-cuda-容器环境)
- [五、 构建公共镜像并创建专属容器 (`alice-torch`)](#五-构建公共镜像并创建专属容器-alice-torch)
- [六、 容器内配置 Python、PyTorch 与项目环境](#六-容器内配置-pythonpytorch-与项目环境)
- [七、 VS Code 远程连接容器开发流程](#七-vs-code-远程连接容器开发流程)
- [八、 后台防断连训练与结果文件获取](#八-后台防断连训练与结果文件获取)
- [九、 日常运维、环境备份与可选扩展](#九-日常运维环境备份与可选扩展)
- [附录：Linux 常用命令速查](#附录linux-常用命令速查)

---

## 一、 目录结构与数据挂载规范

宿主机直接将个人工作区 `/home/<用户名>/work` 挂载至容器内的 `/workspace`。**各项目（如 `FE-GIN`、`my_project_b`）直接整体放入 `projects/` 下，项目内部自行存放数据、模型与输出结果，不在外层额外建立分散的 `data` 和 `results` 目录**。

> 💡 **【个性化调整】** 下方路径中的 `alice` 需替换为成员各自的 Linux 用户名；`projects/` 下的子文件夹名称按各自的实际项目名称存放即可。

```text
宿主机路径                                   容器内路径           说明
/home/alice/work/                       ──> /workspace/         个人工作总目录（核心挂载点）
├── projects/                           ──> /workspace/projects/
│   ├── FE-GIN/                         ──> 完整项目目录 1（保留原项目结构，内部自管数据与结果）
│   │   ├── data/                       ──> 项目自带数据
│   │   ├── trained_models/             ──> 项目训练模型
│   │   ├── results/                    ──> 项目输出结果
│   │   └── requirements.txt
│   └── my_project_b/                   ──> 完整项目目录 2
├── setup/                              ──> /workspace/setup/   依赖清单、锁文件与环境记录
├── .venv/                              ──> /workspace/.venv/   个人 Python 虚拟环境（PyTorch 等）
└── container-home/                     ──> /home/alice/        容器内用户家目录（VS Code 配置等）

/srv/public/                            ──> /public/ (只读)     全组共享公共数据集（管理员维护）
/srv/docker-base/                       ──> (仅宿主机)          公共基础镜像的 Dockerfile 目录
```

> **数据持久性说明**：关闭终端、停止或重启容器均不会丢失任何数据；即使误删容器，挂载在 `/workspace` 下的代码、项目数据及 `.venv` 依然安全保存在宿主机硬盘中。

---

## 二、 宿主机基础环境与网络准备

【执行位置：宿主机本地终端（仅管理员配置一次）】

### 1. 系统检查与基础工具安装

```bash
# 查看当前登录账号、Ubuntu 版本、网卡 IP 及磁盘空间
whoami
cat /etc/os-release
ip -br address
df -h / /home

# 更新软件列表并安装基础维护工具（宿主机源需匹配 26.04 resolute）
sudo apt update
sudo apt install -y ca-certificates curl gnupg git nano openssh-server ubuntu-drivers-common
```

### 2. 双网卡配置（有线 SSH、Wi-Fi 下载）

【执行位置：Ubuntu 宿主机本地终端，由管理员配置】

成员统一 SSH 到服务器的有线地址 `10.0.10.100`（示例地址）。服务器根据回包的源地址使用有线路由表，客户端换 IP 或网段时无需逐台添加路由。普通公网 IPv4 流量优先走 Wi-Fi，有线保留为备用默认出口。

> 💡 **【个性化调整】** 示例中假设有线连接名为 `wired-eth`（网卡 `eno1`），无线连接名为 `Campus-WiFi`（网卡 `wlp0s20f3`），有线地址为 `10.0.10.100/24`，有线网关为 `10.0.10.1`。部署前请先核对实际连接名、网卡名、地址、网段和网关。迁移到其他主机时，确认路由表 `100` 和规则优先级 `10000` 可用后再套用命令。

先确认有线连接已配置正确的地址和网关，且只接有线时能够 SSH 登录。重新激活有线配置可能短暂中断 SSH，请在服务器本机操作。

```bash
nmcli -f NAME,TYPE,DEVICE connection show
ip -br -4 addr
ip -4 route
ip -4 rule show

sudo nmcli connection modify id wired-eth \
  ipv4.route-metric 600 \
  +ipv4.routes "10.0.10.0/24 table=100, 0.0.0.0/0 10.0.10.1 table=100" \
  +ipv4.routing-rules "priority 10000 from 10.0.10.100/32 table 100"
sudo nmcli connection modify id Campus-WiFi ipv4.route-metric 50

sudo nmcli connection up id wired-eth
sudo nmcli radio wifi on
sudo nmcli connection up id Campus-WiFi
```

表 `100` 包含有线直连网段和经有线网关的默认路由。源地址为服务器有线 IP 的流量使用表 `100`，包括发往内网客户端或校外 VPN 客户端的 SSH 回包。Wi-Fi 的 metric 为 `50`，优先于有线的 `600`。

两张网卡均在线后，在宿主机检查：

```bash
ip -4 rule show
ip -4 route show table 100
# 用任一跨网段客户端 IPv4 替换示例地址 10.0.20.45。此命令只查询路由。
ip -4 route get 10.0.20.45 from 10.0.10.100
ip -4 route get 1.1.1.1
curl -4 -fsS --max-time 15 -o /dev/null -w 'HTTP %{http_code}\n' \
  https://archive.ubuntu.com/ubuntu/dists/resolute/Release
```

预期 SSH 回程显示 `via 10.0.10.1 dev eno1 table 100`，公网路由显示 `dev wlp0s20f3`，下载测试返回 `HTTP 200`。最后用不同客户端分别验证内网直连和校外 VPN 登录，两种方式都连接服务器有线 IP。若启用 Wi-Fi 后 SSH 断开，可在服务器本机运行 `sudo nmcli radio wifi off`，先用单有线恢复访问。

### 3. 电源与 Windows RDP 远程桌面（可选）

* **防止休眠**：打开 Ubuntu `设置 -> 电源`，关闭自动挂起（Automatic Suspend），避免空闲时休眠断网。
* **开启 RDP 远程桌面（如需图形界面操作）**：
  1. 在 Ubuntu `设置 -> 系统 -> 远程桌面` 中启用桌面共享并设置强连接密码。
  2. 放行防火墙 3389 端口并重启桌面服务：
     ```bash
     sudo ufw allow 3389/tcp
     systemctl --user restart gnome-remote-desktop
     grdctl status
     ```
  3. Windows 端使用 `.rdp` 配置文件即可远程连接。

---

## 三、 配置用户权限与 SSH 密钥远程连接

*(注：本方案不建立额外用户分组，直接为每个用户独立设置目录权限与 SSH 访问白名单。)*

### 1. 创建账号（新成员）与配置目录权限

【执行位置：宿主机终端】

> 💡 **【个性化调整】**
>
> * 管理员 `alice` 账号在装系统时已存在，**跳过 `adduser` 步骤**；
> * 为其他新成员（如 `member01`）开通时，先执行 `sudo adduser --disabled-password --gecos "" member01` 创建账号，再将下方命令中的 `alice` 全部替换为 `member01`。

```bash
# （仅新增成员时执行）创建无密码 Linux 账号
# sudo adduser --disabled-password --gecos "" member01

# 创建公共数据目录（全组只需执行一次）
sudo install -d -o root -g root -m 0755 /srv/public

# 隔离宿主机家目录权限，防止其他普通用户窥探
sudo chmod 700 /home/alice

# 创建精简工作目录结构
sudo -u alice mkdir -p \
  /home/alice/work/projects \
  /home/alice/work/setup \
  /home/alice/work/container-home

# 启动 SSH 服务并设置开机自启（全组只需执行一次）
sudo systemctl enable --now ssh.service

# 启用防火墙并放行 SSH（22端口）
sudo ufw allow OpenSSH
sudo ufw enable
sudo ufw status

# 查看服务器 SSH 主机指纹（首次连接时用于核对）
sudo ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

### 2. 在个人电脑生成 SSH 密钥并上传公钥

【执行位置：成员各自的个人电脑 Windows PowerShell】

> 💡 **【个性化调整】** 每位成员必须在**自己的电脑**上生成独立密钥，切勿共用私钥！建议将文件名中的 `alice` 替换为自己的用户名（如 `id_ed25519_gpu_member01`）。

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.ssh" | Out-Null
# 生成 ed25519 密钥（可按提示设置私钥口令，或直接回车留空）
ssh-keygen -t ed25519 -a 64 -f "$env:USERPROFILE\.ssh\id_ed25519_gpu_alice"

# 显示公钥内容，复制输出的整行文本发给管理员（或自行粘贴）
Get-Content "$env:USERPROFILE\.ssh\id_ed25519_gpu_alice.pub"
```

【执行位置：宿主机终端】将公钥录入对应用户账号（注意替换 `alice`）：

```bash
sudo install -d -o alice -g alice -m 0700 /home/alice/.ssh
sudo nano /home/alice/.ssh/authorized_keys   # 将复制的公钥整行粘贴进去并保存

sudo chown alice:alice /home/alice/.ssh/authorized_keys
sudo chmod 600 /home/alice/.ssh/authorized_keys
```

### 3. 配置免密快捷登录并禁用密码认证

【执行位置：个人电脑 Windows PowerShell】打开并编辑 SSH 配置文件：

```powershell
notepad "$env:USERPROFILE\.ssh\config"
```

> 💡 **【个性化调整】** 写入以下内容时，其他成员需修改 `Host` 别名、`HostName` 服务器实际 IP、`User` 用户名以及 `IdentityFile` 密钥文件名。

```text
Host gpu-alice
    HostName 10.0.10.100
    User alice
    Port 22
    IdentityFile ~/.ssh/id_ed25519_gpu_alice
    IdentitiesOnly yes
    ServerAliveInterval 30
```

成员按所处网络选择接入方式。两种方式均使用服务器有线地址 `10.0.10.100` 和 `Port 22`。

- **校内 / 内网**：接入校园网或实验室局域网后，直接使用配置好的 SSH 别名登录。
- **校外**：先使用个人账号登录所在机构的校园 VPN（如 RVPN / aTrust 客户端），再使用同一个 SSH 别名登录。成员需具有该服务器的访问权限，并已登记自己的 SSH 公钥。若内网可连、校外已登录 VPN 仍超时，请联系所在单位 IT 服务台核对 VPN 到 `<服务器IP>:22` 的可达性。

测试纯密钥登录：

```powershell
ssh -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no gpu-alice
```

【执行位置：宿主机 SSH 终端】确认密钥登录成功后，禁用密码登录与 Root 远程登录，仅放行白名单用户：

> 💡 **【个性化调整】** 日后每新增一位成员，必须将其用户名追加到下方 `AllowUsers` 后面（用空格分隔，例如 `AllowUsers alice member01 member02`）并重载 SSH 服务，否则新成员无法连接。

```bash
sudo tee /etc/ssh/sshd_config.d/00-server-security.conf >/dev/null <<'EOF'
PubkeyAuthentication yes
AuthenticationMethods publickey
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
UsePAM yes
AllowUsers alice
AllowTcpForwarding local
AllowStreamLocalForwarding local
EOF

# 检查配置语法并重载 SSH 服务
sudo /usr/sbin/sshd -t
sudo systemctl reload ssh.service
```

---

## 四、 安装 NVIDIA 驱动、Docker 与 CUDA 容器环境

【执行位置：宿主机 SSH 终端（全组只需管理员配置一次）】

### 1. 安装 NVIDIA 显卡驱动与监控工具

```bash
# 检查显卡驱动是否已就绪
nvidia-smi
```

若未正常显示 RTX 4090，安装推荐驱动并重启：

```bash
sudo apt install -y linux-headers-$(uname -r)
sudo ubuntu-drivers install
sudo reboot
```

重启并重新 SSH 登录后，安装常用硬件监控工具：

```bash
nvidia-smi   # 确认 RTX 4090 与 24GB 显存正常显示
sudo apt install -y nvtop lm-sensors gnome-shell-extension-manager gir1.2-gtop-2.0
```

*(日常可在宿主机运行 `nvtop` 实时监控显存与 GPU 进程，运行 `sensors` 查看硬件温度。)*

### 2. 安装官方 Docker Engine 并授权用户

* **官方安装文档**：https://docs.docker.com/engine/install/ubuntu/
* **运行参数与数据挂载文档**：https://docs.docker.com/engine/containers/run/

```bash
# 添加 Docker 官方 GPG 密钥
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# 写入官方仓库源
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "$VERSION_CODENAME")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

# 安装 Docker Engine 及插件
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
```

> 💡 **【个性化调整】** 每位需要使用 Docker 的成员都需执行一次以下命令加入 `docker` 组（将 `alice` 替换为对应用户名，重新登录 SSH 后生效）：

```bash
sudo usermod -aG docker alice
```

### 3. 安装 NVIDIA Container Toolkit（打通容器 GPU）

* **官方安装文档**：https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

```bash
# 添加容器工具包仓库密钥与源
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o /tmp/lab-nvidia-container.gpg
sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg /tmp/lab-nvidia-container.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list -o /tmp/nvidia-container-toolkit.list
sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' /tmp/nvidia-container-toolkit.list | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 安装并配置 NVIDIA 运行时
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

#### 配置国内镜像加速（可选）与状态联合验证

如需配置镜像加速，编辑 `/etc/docker/daemon.json`（注意保留 `nvidia-ctk` 已写入的 `runtimes` 字段，切勿直接覆盖）：

```bash
sudo nano /etc/docker/daemon.json
```

参考合并内容如下：

```json
{
    "runtimes": {
        "nvidia": {
            "args": [],
            "path": "nvidia-container-runtime"
        }
    },
    "registry-mirrors": [
        "https://docker.m.daocloud.io",
        "https://docker.nju.edu.cn",
        "https://docker.mirrors.sjtug.sjtu.edu.cn"
    ]
}
```

重启 Docker 并执行联合验证：

```bash
sudo systemctl restart docker

# 一键验证宿主机驱动与容器运行时状态
nvidia-smi >/dev/null 2>&1 && echo "NVIDIA driver OK" || (echo "NVIDIA driver issue"; exit 1)
sudo docker info 2>/dev/null | grep -q "Runtime.*nvidia" && echo "NVIDIA Container Toolkit OK" || (echo "NVIDIA Container Toolkit not configured"; exit 1)

# 运行一次性 GPU 测试容器
sudo docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi
```

*(验证通过后，说明容器已完全打通宿主机的显卡驱动，无需在宿主机单独安装 CUDA Toolkit，容器内直接安装对应版本的 PyTorch 即可。)*

---

## 五、 构建公共镜像并创建专属容器 (`alice-torch`)

【执行位置：宿主机 SSH 终端】

### 1. 构建全组共享的基础镜像 (`dev-base:ubuntu24.04-v1`)

*(全组只需构建一次，所有成员共享底层镜像层。)*

```bash
sudo install -d -m 0755 /srv/docker-base

sudo tee /srv/docker-base/Dockerfile >/dev/null <<'EOF'
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive

# 安装基础系统工具与编译依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl wget gnupg git nano less build-essential pkg-config \
    procps unzip xz-utils tmux \
    && rm -rf /var/lib/apt/lists/*

# 释放基础镜像默认的 UID/GID 1000，避免与宿主机用户冲突
RUN if id ubuntu >/dev/null 2>&1; then userdel ubuntu; fi \
    && if getent group ubuntu >/dev/null; then groupdel ubuntu; fi

WORKDIR /workspace
CMD ["sleep", "infinity"]
EOF

# 构建基础镜像
sudo docker build -t dev-base:ubuntu24.04-v1 /srv/docker-base
```

### 2. 创建并启动个人专属容器

> 💡 **【个性化调整】** 为其他成员创建容器时，只需修改第一行的 `TARGET_USER=alice`（例如改为 `TARGET_USER=member01`），后续所有 UID、GID、挂载路径及容器名（`<用户名>-torch`）均会自动适配对应成员。

```bash
# 指定目标用户名（其他成员请修改此处）
TARGET_USER=alice
CONTAINER_NAME="${TARGET_USER}-torch"
USER_UID=$(id -u "$TARGET_USER")
USER_GID=$(id -g "$TARGET_USER")

# 创建并启动长期容器
sudo docker run -d \
  --name "$CONTAINER_NAME" \
  --restart unless-stopped \
  --init \
  --gpus all \
  --shm-size=2g \
  --user "$USER_UID:$USER_GID" \
  --env "HOME=/home/$TARGET_USER" \
  --env "USER=$TARGET_USER" \
  --workdir /workspace \
  --mount "type=bind,source=/home/$TARGET_USER/work,target=/workspace" \
  --mount "type=bind,source=/home/$TARGET_USER/work/container-home,target=/home/$TARGET_USER" \
  --mount type=bind,source=/srv/public,target=/public,readonly \
  dev-base:ubuntu24.04-v1

# 在容器内部注册对应用户与组
sudo docker exec --user root "$CONTAINER_NAME" groupadd --gid "$USER_GID" "$TARGET_USER"
sudo docker exec --user root "$CONTAINER_NAME" useradd --no-create-home --uid "$USER_UID" --gid "$USER_GID" --home-dir "/home/$TARGET_USER" --shell /bin/bash "$TARGET_USER"

# 检查容器用户身份（应显示 uid/gid 与宿主机完全一致）
sudo docker exec "$CONTAINER_NAME" id
```

---

## 六、 容器内配置 Python、PyTorch 与项目环境

* **Python venv 官方文档**：https://docs.python.org/3/library/venv.html
* **PyTorch 版本与 CUDA 安装命令官网**：https://pytorch.org/get-started/previous-versions/

### 1. 安装 Python 并进入个人容器

【执行位置：宿主机 SSH 终端】  
*(以下命令使用 `$(id -un)-torch`，会自动匹配当前登录用户的专属容器。)*

```bash
CONTAINER_NAME="$(id -un)-torch"
docker start "$CONTAINER_NAME"

# 在容器内安装 Python 3.12 与 venv 模块（若基础镜像未装 tmux 可顺便补装）
docker exec --user root "$CONTAINER_NAME" apt-get update
docker exec --user root "$CONTAINER_NAME" apt-get install -y python3 python3-venv python3-dev tmux

# 以普通用户身份进入容器终端
docker exec -it "$CONTAINER_NAME" bash
```

### 2. 创建虚拟环境并安装 GPU 版 PyTorch

【执行位置：容器内部终端】

> 💡 **【个性化调整】**
>
> * 示例安装的是 `torch==2.14.1` (CUDA 12.6)。**不同项目**若需要特定版本的 PyTorch 或 CUDA（如 `cu118`、`cu121`、`cu124`），请查阅上方 PyTorch 官网替换安装命令；
> * 若某成员拥有两个依赖完全冲突的项目，可在 `/workspace/` 下创建第二个虚拟环境（例如 `python3 -m venv /workspace/.venv-proj2`）进行隔离。

```bash
# 创建并激活个人虚拟环境
python3 -m venv /workspace/.venv
source /workspace/.venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 安装 PyTorch (按项目实际需求调整版本与 CUDA 源)
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

# 纯 PyTorch GPU 算力与反向传播验证（此时尚未安装 numpy，仅使用原生 torch API 测试）
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; x = torch.ones((64, 64), device='cuda', requires_grad=True); y = (x * 2.0).sum(); y.backward(); print('Device:', torch.cuda.get_device_name(0), '| Grad check:', float(x.grad[0, 0]) == 2.0, '| GPU PASS')"

# 生成 Torch 版本约束文件，防止后续安装其他库时意外覆盖 GPU 版 PyTorch
python -c "import pathlib, torch; pathlib.Path('/workspace/setup/torch-constraints.txt').write_text('torch==' + str(torch.__version__) + '\n')"
```

### 3. 安装项目依赖并运行项目

【执行位置：已激活 `.venv` 的容器终端】

> 💡 **【个性化调整】** 将下方的 `FE-GIN` 与 `requirements.txt` 替换为成员实际的项目文件夹名称与依赖清单路径。

```bash
# 激活虚拟环境
source /workspace/.venv/bin/activate

# 进入完整项目目录
cd /workspace/projects/FE-GIN

# 带 Torch 版本约束安装项目依赖（包含 numpy、scipy 等）
python -m pip install -c /workspace/setup/torch-constraints.txt -r requirements.txt

# 检查依赖兼容性后即可按项目 README 运行脚本
python -m pip check
```

*(提示：若项目代码或配置文件中写死了原开发电脑的 Windows/Mac 绝对路径，请将其修改为相对路径或 `/workspace/projects/<项目名>/...`。)*

---

## 七、 VS Code 远程连接容器开发流程

* **VS Code 连接运行中容器官方文档**：https://code.visualstudio.com/docs/devcontainers/attach-container

【执行位置：个人电脑 VS Code】本地电脑安装 **VS Code** 以及 Microsoft 的 **Remote - SSH** 和 **Dev Containers** 扩展（无需本地安装 Docker）。

> 💡 **【个性化调整】** 以下步骤中的 `gpu-alice`、`/alice-torch` 以及项目路径需替换为成员各自配置的 SSH 别名、专属容器名与实际项目目录。

1. 按 `Ctrl+Shift+P`，运行 **`Remote-SSH: Connect to Host`**，选择 **`gpu-alice`**。
2. 远程连接成功后，再次按 `Ctrl+Shift+P`，运行 **`Dev Containers: Attach to Running Container...`**。
3. 在下拉列表中选择自己的容器 **`/alice-torch`**（切勿误选其他成员的容器）。
4. 在新弹出的容器窗口中，点击 `File -> Open Folder`，直接打开具体项目文件夹（如 **`/workspace/projects/FE-GIN`**）或总工作区 `/workspace`。
5. 在容器内安装 VS Code 的 **Python** 扩展（如需使用 `.ipynb` 再安装 **Jupyter** 扩展）。
6. 按 `Ctrl+Shift+P` 运行 **`Python: Select Interpreter`**，选择 **`/workspace/.venv/bin/python`**（若建了多套虚拟环境，选择对应的 `.venv-*`）。

---

## 八、 后台防断连训练与结果文件获取

### 1. 账户退出/断开连接时如何保持脚本持续运行？

* **直接运行会中断**：如果在终端里直接输入 `python train.py`，一旦关闭 VS Code、断开 SSH 或电脑休眠，终端会向前台进程发送挂断信号，**训练脚本会立即终止**（容器本身仍在运行）。
* **后台挂起运行（推荐）**：由于专属容器是长期运行的，使用 `tmux` 或 `nohup` 让脚本脱离当前终端会话后，**即使退出账号、关掉个人电脑，训练任务依然会在服务器显卡上持续运行**（除非宿主机服务器本身重启或断电）。

#### 方式 A：`tmux` 终端复用器（最推荐，适合交互查看与多任务）

```bash
# 1. 创建一个名为 train 的后台会话（多任务可起不同名字）
tmux new -s train

# 2. 在会话内激活环境并正常启动训练
source /workspace/.venv/bin/activate
cd /workspace/projects/<你的项目目录>
python train.py

# 3. 安全脱离会话：先按 Ctrl+B，松开后再按 D（此时可放心关闭 SSH 或 VS Code）
# 4. 下次重新登录容器后，恢复画面查看训练进度：
tmux attach -t train
```

#### 方式 B：`nohup` 后台运行（适合单任务日志重定向）

```bash
source /workspace/.venv/bin/activate
cd /workspace/projects/<你的项目目录>

# 使用 -u 参数关闭输出缓冲，将训练日志实时写入 train.log 并放入后台
nohup python -u train.py > train.log 2>&1 &

# 随时查看实时训练日志（按 Ctrl+C 退出查看，不会中断训练）
tail -f train.log
```

### 2. 结果文件存放位置与本地下载

* **无需额外导出**：因为宿主机 `/home/<用户名>/work` 与容器 `/workspace` 是实时双向挂载的（同一块硬盘空间），脚本保存在 `/workspace` 下的所有模型权重、图表和日志，都会**实时同步出现**在宿主机对应的 `/home/<用户名>/work/` 目录中，且文件归属直接为该用户本人。
* **下载到本地**：直接在 VS Code 左侧文件浏览器中右键点击结果文件或文件夹选择 **`Download...`**，或使用 WinSCP / Xftp 连接服务器直接下载即可。
* **避坑提醒**：切勿将结果保存在 `/workspace` 和 `/home/<用户名>` 之外的容器系统目录（如 `/tmp` 或 `/root`），未挂载目录的文件不会出现在宿主机中。

---

## 九、 日常运维、环境备份与可选扩展

### 1. 日常使用与环境快照备份

* **日常启动**：关闭 VS Code 或断开 SSH 不会停止容器；每次在终端运行代码前只需执行 `source /workspace/.venv/bin/activate`。
* **导出环境记录**：项目调试稳定后，在容器内保存包版本快照（多项目建议分别导出至如 `requirements-proj1.lock.txt`）：
  ```bash
  python -m pip freeze > /workspace/setup/requirements.lock.txt
  python --version > /workspace/setup/python-version.txt
  ```
* **磁盘检查**：在宿主机运行 `df -h / /home` 与 `docker system df` 查看空间占用（切勿执行 `docker system prune -a`，以免误删公共镜像）。

### 2. 新成员标准化开通 SOP（管理员速查）

为新成员（以 `member01` 为例）开通同款标准化环境时，遵循以下最小权限与无损复刻流程：

1. **宿主机账号隔离与全局桌面扩展共享**（不授予宿主机 `sudo` 权限，仅加入 `docker` 组）：
   ```bash
   sudo adduser --disabled-password --gecos "" member01
   sudo usermod -aG docker member01
   sudo chmod 700 /home/member01
   sudo -u member01 mkdir -p /home/member01/work/{projects,setup,container-home}

   # 将管理员已安装的 GNOME 监控扩展共享至系统全局目录（仅需执行一次）
   sudo mkdir -p /usr/share/gnome-shell/extensions
   sudo cp -rn /home/alice/.local/share/gnome-shell/extensions/* /usr/share/gnome-shell/extensions/ 2>/dev/null || true
   sudo chmod -R a+rX /usr/share/gnome-shell/extensions/
   ```
2. **SSH 公钥无损录入与单行校验**（推荐成员用 `ssh-keygen -t ed25519 -a 64 -N '""'` 生成后直接发送 `.pub` 文件，避免复制粘贴引入换行）：
   ```bash
   sudo install -d -o member01 -g member01 -m 0700 /home/member01/.ssh
   sudo cp /tmp/id_ed25519_gpu_member01.pub /home/member01/.ssh/authorized_keys
   sudo chown member01:member01 /home/member01/.ssh/authorized_keys
   sudo chmod 600 /home/member01/.ssh/authorized_keys
   rm -f /tmp/id_ed25519_gpu_member01.pub

   # 校验公钥为严格单行（输出应为 1），随后追加到 AllowUsers 并原子重载 SSH
   sudo wc -l /home/member01/.ssh/authorized_keys
   sudo /usr/sbin/sshd -t && sudo systemctl reload ssh.service
   ```
3. **标准科学计算基线复刻与联合验证**（创建 `member01-torch` 容器并装好 PyTorch 与 `torch-constraints.txt` 后执行）：
   ```bash
   cat <<'EOF' > /workspace/setup/requirements.txt
   numpy==2.3.5
   scipy==1.16.3
   matplotlib==3.10.7
   pandas==2.3.3
   pyxlsb==1.0.10
   openpyxl==3.1.5
   torch==2.14.1
   EOF

   python -m pip install -c /workspace/setup/torch-constraints.txt -r /workspace/setup/requirements.txt
   python -m pip check
   python -c "import sys, torch, numpy, scipy, matplotlib, pandas, pyxlsb, openpyxl; print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| All imports OK')"
   python -m pip freeze > /workspace/setup/requirements.lock.txt
   ```

### 3. 可选：在容器内编译安装其他版本 Python

* **Python 官方源码下载页**：https://www.python.org/downloads/

若某项目需要特定版本（如 Python 3.10.15），可在不覆盖系统 Python 的前提下编译至 `/workspace/python/`：

```bash
# 1. 【宿主机执行】安装编译依赖
CONTAINER_NAME="$(id -un)-torch"
docker exec --user root "$CONTAINER_NAME" apt-get update
docker exec --user root "$CONTAINER_NAME" apt-get install -y libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev libffi-dev liblzma-dev uuid-dev tk-dev

# 2. 【容器内执行】输入完整版本号并编译安装
read -r -p "请输入完整 Python 版本号（例如 3.10.15）：" PY_VERSION
mkdir -p /workspace/setup/python-build /workspace/python && cd /workspace/setup/python-build
curl -fLO "https://www.python.org/ftp/python/$PY_VERSION/Python-$PY_VERSION.tar.xz"
tar -xf "Python-$PY_VERSION.tar.xz" && cd "Python-$PY_VERSION"
./configure --prefix="/workspace/python/$PY_VERSION" --with-ensurepip=install
make -j4 && make altinstall

# 3. 创建独立虚拟环境
PY_MINOR="${PY_VERSION%.*}"
"/workspace/python/$PY_VERSION/bin/python$PY_MINOR" -m venv "/workspace/.venv-$PY_MINOR"
source "/workspace/.venv-$PY_MINOR/bin/activate"
```

---

## 附录：Linux 常用命令速查

| 命令                                  | 功能说明                             |
| :------------------------------------ | :----------------------------------- |
| `cd ~` 或 `cd`                    | 切换到当前用户主目录                 |
| `cd -` / `cd ..` / `cd /`       | 返回上一次目录 / 上一级目录 / 根目录 |
| `mkdir -p a/b`                      | 递归创建多级文件夹                   |
| `rm -rf <目录或文件>`               | 强制删除文件或目录（慎用）           |
| `find /workspace -name "*.py"`      | 按名称搜索文件                       |
| `sudo passwd root`                  | 设置或修改 root 密码                 |
| `sudo passwd -l root` / `-u root` | 锁定 / 解锁 root 账号                |
