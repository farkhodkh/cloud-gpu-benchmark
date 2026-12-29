#!/usr/bin/env bash
# cloud/bootstrap_ubuntu.sh — подготовка облачной VM Ubuntu 22.04/24.04 с GPU NVIDIA:
#   Docker Engine (официальный apt-репозиторий Docker) + NVIDIA Container Toolkit (закреплённая версия)
#   + базовая защита SSH и ufw. Идемпотентен: повторный запуск ничего не ломает и пропускает готовые шаги.
# Запускается НА VM (Lambda, Nebius, VM-инстансы Vast.ai), не на Mac и не внутри пода Runpod/контейнера Vast.ai
# (там Docker недоступен — под сам является контейнером). В курсе НЕ запускался: нужен облачный GPU NVIDIA.
#
#   sudo bash cloud/bootstrap_ubuntu.sh            # всё
#   SKIP_HARDEN=1 sudo bash cloud/bootstrap_ubuntu.sh
#
# Драйвер NVIDIA скрипт НЕ ставит: на облачных образах (Lambda Stack, Nebius ubuntu24.04-cuda13.0) он уже есть
# и подобран провайдером. Если nvidia-smi не работает — ставьте драйвер по документации провайдера.
# Источники команд (проверено 2026-12-22):
#   https://docs.docker.com/engine/install/ubuntu/
#   https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
set -euo pipefail

NVIDIA_CONTAINER_TOOLKIT_VERSION="${NVIDIA_CONTAINER_TOOLKIT_VERSION:-1.20.3-1}"
CHECK_IMAGE="${CHECK_IMAGE:-nvidia/cuda:13.5.1-base-ubuntu24.04}"
SKIP_HARDEN="${SKIP_HARDEN:-0}"

step() { printf '\n==> %s\n' "$*"; }
skip() { printf '    пропуск: %s\n' "$*"; }

[ "$(id -u)" -eq 0 ] || { echo "запустите через sudo"; exit 1; }
. /etc/os-release
case "${VERSION_ID}" in
  22.04|24.04) ;;
  *) echo "проверено только на Ubuntu 22.04/24.04, у вас ${PRETTY_NAME}"; exit 1 ;;
esac
export DEBIAN_FRONTEND=noninteractive

step "1. Драйвер NVIDIA (только проверка)"
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader; then
  :
else
  echo "nvidia-smi не работает: драйвер не установлен или GPU не выделен. Остановитесь и проверьте образ VM."
  exit 1
fi

step "2. Docker Engine из репозитория Docker"
if command -v docker >/dev/null && docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
  skip "Docker $(docker version --format '{{.Server.Version}}') уже работает"
else
  apt-get update
  apt-get install -y ca-certificates curl
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${UBUNTU_CODENAME:-$VERSION_CODENAME}
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
  apt-get update
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
if [ -n "${SUDO_USER:-}" ] && ! id -nG "$SUDO_USER" | grep -qw docker; then
  usermod -aG docker "$SUDO_USER"
  echo "    $SUDO_USER добавлен в группу docker (перелогиньтесь)"
fi

step "3. NVIDIA Container Toolkit ${NVIDIA_CONTAINER_TOOLKIT_VERSION}"
if dpkg-query -W -f='${Version}' nvidia-container-toolkit 2>/dev/null | grep -qx "${NVIDIA_CONTAINER_TOOLKIT_VERSION}"; then
  skip "nvidia-container-toolkit ${NVIDIA_CONTAINER_TOOLKIT_VERSION} уже установлен"
else
  apt-get install -y --no-install-recommends ca-certificates curl gnupg2
  if [ ! -f /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg ]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  fi
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update
  apt-get install -y \
    nvidia-container-toolkit="${NVIDIA_CONTAINER_TOOLKIT_VERSION}" \
    nvidia-container-toolkit-base="${NVIDIA_CONTAINER_TOOLKIT_VERSION}" \
    libnvidia-container-tools="${NVIDIA_CONTAINER_TOOLKIT_VERSION}" \
    libnvidia-container1="${NVIDIA_CONTAINER_TOOLKIT_VERSION}"
fi
if docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"'; then
  skip "рантайм nvidia уже прописан в Docker"
else
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

step "4. Проверка: nvidia-smi внутри контейнера (${CHECK_IMAGE})"
docker run --rm --gpus all "${CHECK_IMAGE}" nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [ "${SKIP_HARDEN}" = "1" ]; then
  skip "защита SSH и ufw (SKIP_HARDEN=1)"
else
  step "5. SSH только по ключу, root без пароля"
  CONF=/etc/ssh/sshd_config.d/90-normabim.conf
  if [ -f "$CONF" ]; then
    skip "$CONF уже есть"
  else
    if ! ls /home/*/.ssh/authorized_keys /root/.ssh/authorized_keys >/dev/null 2>&1; then
      echo "    нет ни одного authorized_keys — НЕ отключаю пароли, чтобы не потерять доступ"; exit 1
    fi
    cat > "$CONF" <<'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
EOF
    sshd -t                                   # ошибка в конфиге → set -e остановит скрипт до перезагрузки sshd
    systemctl reload ssh 2>/dev/null || systemctl reload sshd
  fi

  step "6. ufw: снаружи открыт только SSH; Jupyter/vLLM/Triton/Grafana — через SSH-туннель"
  apt-get install -y ufw
  ufw allow OpenSSH
  ufw default deny incoming
  ufw default allow outgoing
  ufw --force enable
  ufw status verbose
  echo "    Внимание: Docker публикует порты в обход ufw (свои правила iptables)."
  echo "    Поэтому в compose пишем \"127.0.0.1:8000:8000\", а не \"8000:8000\"."
fi

step "Готово. Дальше: python3 cloud/gpu_preflight.py --profile all"
