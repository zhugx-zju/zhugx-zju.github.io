# Ubuntu Deep Learning Server Setup & Operations Guide

**Target Stack**: Ubuntu Desktop 26.04.1 (Host) / NVIDIA RTX 4090 / Docker Engine + NVIDIA Container Toolkit / VS Code Remote  
**Architecture**: The host centrally manages networking, key-only SSH, GPU drivers, and a shared Docker base image. Each user gets an isolated Linux account and a long-running personal container (e.g., `alice-torch`), using Python `venv` inside the container for project isolation (no Conda).

> **Note**: All usernames (`alice`), IP addresses (`10.0.10.100`), gateways, and network profile names in this guide are sanitized placeholder examples. Replace them with your actual environment values.

---

## 1. Directory & Bind-Mount Layout

Each user's host directory `/home/<user>/work` is bind-mounted directly to `/workspace` inside their personal container. Each project (e.g., `FE-GIN`, `my_project_b`) lives intact under `projects/` and manages its own data, checkpoints, and outputs internally.

```text
Host Path                                    Container Path      Notes
/home/alice/work/                       ──> /workspace/         Personal workspace (bind mount)
├── projects/                           ──> /workspace/projects/
│   ├── FE-GIN/                         ──> Project 1 (self-contained data/models/results)
│   │   ├── data/
│   │   ├── trained_models/
│   │   ├── results/
│   │   └── requirements.txt
│   └── my_project_b/                   ──> Project 2
├── setup/                              ──> /workspace/setup/   Lockfiles & constraints
├── .venv/                              ──> /workspace/.venv/   Python virtual environment
└── container-home/                     ──> /home/alice/        Container home (VS Code server)

/srv/public/                            ──> /public/ (ro)       Shared read-only datasets
/srv/docker-base/                       ──> (host only)         Shared base Dockerfile
```

> **Persistence**: Closing terminals, stopping, or removing a container never deletes files under `/workspace`—all code, data, and `.venv` remain safely on the host disk.

---

## 2. Host Setup & Dual-NIC Routing

### 2.1 System Inspection & Base Packages

```bash
whoami
cat /etc/os-release
ip -br address
df -h / /home

sudo apt update
sudo apt install -y ca-certificates curl gnupg git nano openssh-server ubuntu-drivers-common
```

### 2.2 Dual-NIC Policy Routing (Wired SSH + Wi-Fi Internet)

Users SSH to the server's wired IP `10.0.10.100`. Source-based policy routing (table `100`) ensures all SSH return traffic leaves via the wired gateway `10.0.10.1` regardless of client subnet or VPN, while general IPv4 internet downloads prefer Wi-Fi (metric `50` vs. wired `600`).

```bash
nmcli -f NAME,TYPE,DEVICE connection show
ip -br -4 addr

sudo nmcli connection modify id wired-eth \
  ipv4.route-metric 600 \
  +ipv4.routes "10.0.10.0/24 table=100, 0.0.0.0/0 10.0.10.1 table=100" \
  +ipv4.routing-rules "priority 10000 from 10.0.10.100/32 table 100"
sudo nmcli connection modify id Campus-WiFi ipv4.route-metric 50

sudo nmcli connection up id wired-eth
sudo nmcli radio wifi on
sudo nmcli connection up id Campus-WiFi
```

Verify return-path routing and public internet reachability:

```bash
ip -4 rule show
ip -4 route show table 100
ip -4 route get 10.0.20.45 from 10.0.10.100
ip -4 route get 1.1.1.1
curl -4 -fsS --max-time 15 -o /dev/null -w 'HTTP %{http_code}\n' \
  https://archive.ubuntu.com/ubuntu/dists/resolute/Release
```

### 2.3 Power Management & Optional RDP

* Disable Automatic Suspend in Ubuntu `Settings -> Power`.
* For optional GUI access via RDP, enable Remote Desktop in Settings and open port `3389/tcp`:
  ```bash
  sudo ufw allow 3389/tcp
  systemctl --user restart gnome-remote-desktop
  grdctl status
  ```

---

## 3. User Permissions & Key-Only SSH

### 3.1 Account Provisioning & Host Isolation

```bash
# For new members only:
# sudo adduser --disabled-password --gecos "" member01

sudo install -d -o root -g root -m 0755 /srv/public
sudo chmod 700 /home/alice
sudo -u alice mkdir -p /home/alice/work/projects /home/alice/work/setup /home/alice/work/container-home

sudo systemctl enable --now ssh.service
sudo ufw allow OpenSSH
sudo ufw enable
sudo ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

### 3.2 Client Key Generation & Public Key Install

On client Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.ssh" | Out-Null
ssh-keygen -t ed25519 -a 64 -f "$env:USERPROFILE\.ssh\id_ed25519_gpu_alice"
Get-Content "$env:USERPROFILE\.ssh\id_ed25519_gpu_alice.pub"
```

On the host terminal:

```bash
sudo install -d -o alice -g alice -m 0700 /home/alice/.ssh
sudo nano /home/alice/.ssh/authorized_keys
sudo chown alice:alice /home/alice/.ssh/authorized_keys
sudo chmod 600 /home/alice/.ssh/authorized_keys
```

### 3.3 SSH Config & Hardening (Disable Passwords & Root)

Add to `~/.ssh/config` on the client (connect directly on LAN/campus network, or via institutional VPN when off-campus):

```text
Host gpu-alice
    HostName 10.0.10.100
    User alice
    Port 22
    IdentityFile ~/.ssh/id_ed25519_gpu_alice
    IdentitiesOnly yes
    ServerAliveInterval 30
```

Verify key-only login, then enforce `AllowUsers` whitelist and disable password/root authentication on the host:

```bash
ssh -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no gpu-alice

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

sudo /usr/sbin/sshd -t
sudo systemctl reload ssh.service
```

---

## 4. NVIDIA Driver, Docker Engine & Container Toolkit

### 4.1 NVIDIA Driver & Monitoring

```bash
nvidia-smi
# If driver is missing:
sudo apt install -y linux-headers-$(uname -r)
sudo ubuntu-drivers install
sudo reboot

# After reboot:
sudo apt install -y nvtop lm-sensors gnome-shell-extension-manager gir1.2-gtop-2.0
```

### 4.2 Docker Engine & User Group

```bash
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "$VERSION_CODENAME")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker alice
```

### 4.3 NVIDIA Container Toolkit & Verification

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o /tmp/lab-nvidia-container.gpg
sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg /tmp/lab-nvidia-container.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list -o /tmp/nvidia-container-toolkit.list
sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' /tmp/nvidia-container-toolkit.list | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

sudo docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi
```

---

## 5. Shared Base Image & Personal Container (`alice-torch`)

### 5.1 Build Shared Base Image (`dev-base:ubuntu24.04-v1`)

```bash
sudo install -d -m 0755 /srv/docker-base

sudo tee /srv/docker-base/Dockerfile >/dev/null <<'EOF'
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl wget gnupg git nano less build-essential pkg-config \
    procps unzip xz-utils tmux \
    && rm -rf /var/lib/apt/lists/*

RUN if id ubuntu >/dev/null 2>&1; then userdel ubuntu; fi \
    && if getent group ubuntu >/dev/null; then groupdel ubuntu; fi

WORKDIR /workspace
CMD ["sleep", "infinity"]
EOF

sudo docker build -t dev-base:ubuntu24.04-v1 /srv/docker-base
```

### 5.2 Launch Per-User Persistent Container

```bash
TARGET_USER=alice
CONTAINER_NAME="${TARGET_USER}-torch"
USER_UID=$(id -u "$TARGET_USER")
USER_GID=$(id -g "$TARGET_USER")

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

sudo docker exec --user root "$CONTAINER_NAME" groupadd --gid "$USER_GID" "$TARGET_USER"
sudo docker exec --user root "$CONTAINER_NAME" useradd --no-create-home --uid "$USER_UID" --gid "$USER_GID" --home-dir "/home/$TARGET_USER" --shell /bin/bash "$TARGET_USER"
sudo docker exec "$CONTAINER_NAME" id
```

---

## 6. Python `venv`, PyTorch & Project Dependencies

### 6.1 Install Python & Enter Container

```bash
CONTAINER_NAME="$(id -un)-torch"
docker start "$CONTAINER_NAME"
docker exec --user root "$CONTAINER_NAME" apt-get update
docker exec --user root "$CONTAINER_NAME" apt-get install -y python3 python3-venv python3-dev tmux
docker exec -it "$CONTAINER_NAME" bash
```

### 6.2 Create `venv`, Install GPU PyTorch & Pin Constraints

```bash
python3 -m venv /workspace/.venv
source /workspace/.venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); assert torch.cuda.is_available(); x = torch.ones((64, 64), device='cuda', requires_grad=True); (x * 2.0).sum().backward(); print('Device:', torch.cuda.get_device_name(0), '| GPU PASS')"

python -c "import pathlib, torch; pathlib.Path('/workspace/setup/torch-constraints.txt').write_text('torch==' + str(torch.__version__) + '\n')"
```

### 6.3 Install Project Requirements

```bash
source /workspace/.venv/bin/activate
cd /workspace/projects/FE-GIN
python -m pip install -c /workspace/setup/torch-constraints.txt -r requirements.txt
python -m pip check
```

---

## 7. VS Code Remote Container Workflow

1. Install Microsoft's **Remote - SSH** and **Dev Containers** extensions locally (no local Docker required).
2. Press `Ctrl+Shift+P` -> **`Remote-SSH: Connect to Host`** -> select `gpu-alice`.
3. Press `Ctrl+Shift+P` -> **`Dev Containers: Attach to Running Container...`** -> select `/alice-torch`.
4. Open `/workspace/projects/FE-GIN` (or `/workspace`), install the Python extension in the container, and select interpreter `/workspace/.venv/bin/python`.

---

## 8. Detached Training & Result Sync

Running `python train.py` directly in a foreground shell terminates on SSH/VS Code disconnect. Use `tmux` (recommended) or `nohup` so jobs persist inside the running container:

```bash
# Option A: tmux (recommended)
tmux new -s train
source /workspace/.venv/bin/activate
cd /workspace/projects/<project>
python train.py
# Detach: Ctrl+B then D  |  Reattach later: tmux attach -t train

# Option B: nohup
nohup python -u train.py > train.log 2>&1 &
tail -f train.log
```

Because `/workspace` is bind-mounted to `/home/<user>/work`, all checkpoints and logs appear immediately on the host with your UID/GID and can be downloaded via VS Code or WinSCP/Xftp.

---

## 9. Maintenance, Snapshots & Custom Python

```bash
# Export dependency lockfile inside container
python -m pip freeze > /workspace/setup/requirements.lock.txt
python --version > /workspace/setup/python-version.txt

# Check disk usage on host (avoid `docker system prune -a` to protect shared base image)
df -h / /home
docker system df
```

### 9.1 New Member Onboarding SOP (Least-Privilege Standard)

When provisioning a new member (e.g., `member01`) with an identical environment:

1. **Isolated non-sudo account & shared GNOME extensions** (add to `docker` group only; no host `sudo`):
   ```bash
   sudo adduser --disabled-password --gecos "" member01
   sudo usermod -aG docker member01
   sudo chmod 700 /home/member01
   sudo -u member01 mkdir -p /home/member01/work/{projects,setup,container-home}

   # Share admin GNOME monitoring extensions globally (one-time)
   sudo mkdir -p /usr/share/gnome-shell/extensions
   sudo cp -rn /home/alice/.local/share/gnome-shell/extensions/* /usr/share/gnome-shell/extensions/ 2>/dev/null || true
   sudo chmod -R a+rX /usr/share/gnome-shell/extensions/
   ```
2. **Lossless `.pub` import & single-line verification** (have the member send the `.pub` file directly to avoid copy-paste line breaks):
   ```bash
   sudo install -d -o member01 -g member01 -m 0700 /home/member01/.ssh
   sudo cp /tmp/id_ed25519_gpu_member01.pub /home/member01/.ssh/authorized_keys
   sudo chown member01:member01 /home/member01/.ssh/authorized_keys
   sudo chmod 600 /home/member01/.ssh/authorized_keys
   rm -f /tmp/id_ed25519_gpu_member01.pub

   sudo wc -l /home/member01/.ssh/authorized_keys   # Must output 1
   sudo /usr/sbin/sshd -t && sudo systemctl reload ssh.service
   ```
3. **Reproducible scientific stack & joint import verification** (inside `member01-torch` after installing PyTorch and `torch-constraints.txt`):
   ```bash
   python -m pip install -c /workspace/setup/torch-constraints.txt -r /workspace/setup/requirements.txt
   python -m pip check
   python -c "import sys, torch, numpy, scipy, matplotlib, pandas, pyxlsb, openpyxl; print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| All imports OK')"
   python -m pip freeze > /workspace/setup/requirements.lock.txt
   ```

Optional: compile an alternate Python version (e.g., 3.10.15) into `/workspace/python/` without touching system Python:

```bash
# On host:
CONTAINER_NAME="$(id -un)-torch"
docker exec --user root "$CONTAINER_NAME" apt-get update
docker exec --user root "$CONTAINER_NAME" apt-get install -y libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev libffi-dev liblzma-dev uuid-dev tk-dev

# Inside container:
PY_VERSION=3.10.15
mkdir -p /workspace/setup/python-build /workspace/python && cd /workspace/setup/python-build
curl -fLO "https://www.python.org/ftp/python/$PY_VERSION/Python-$PY_VERSION.tar.xz"
tar -xf "Python-$PY_VERSION.tar.xz" && cd "Python-$PY_VERSION"
./configure --prefix="/workspace/python/$PY_VERSION" --with-ensurepip=install
make -j4 && make altinstall
```

---

## Appendix: Linux Command Cheat Sheet

| Command | Description |
| :--- | :--- |
| `cd ~` / `cd -` / `cd ..` | Home / previous / parent directory |
| `mkdir -p a/b` | Create nested directories recursively |
| `rm -rf <path>` | Force remove file or directory (use with caution) |
| `find /workspace -name "*.py"` | Search files by name |
| `sudo passwd -l root` / `-u root` | Lock / unlock root account |
