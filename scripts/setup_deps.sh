#!/usr/bin/env bash
# Echo Trash 실행에 필요한 패키지 한 번에 설치 (Ubuntu 24.04 + ROS 2 Jazzy 가 이미 설치된 PC 기준)
#   사용: bash scripts/setup_deps.sh          (저장소 루트에서, sudo 비밀번호 필요)
#   하는 일: ① apt 로 Nav2·cv_bridge·rqt·tkinter 등 ② 인식 노드용 가상환경 ~/venvs/yolo + RF-DETR ③ colcon build
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${ECHO_VENV:-$HOME/venvs/yolo}"     # 런치가 기본으로 찾는 경로 (ECHO_YOLO_PY 로 바꿀 수 있음)

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    echo "[오류] ROS 2 Jazzy 가 없습니다 (/opt/ros/jazzy). 먼저 ROS 2 Jazzy Desktop 을 설치하세요."; exit 1
fi

echo "[1/3] apt 패키지 (Nav2 · cv_bridge · rqt_image_view · colcon · 파이썬 라이브러리 · tkinter)"
sudo apt-get update
sudo apt-get install -y \
    ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-mppi-controller \
    ros-jazzy-cv-bridge ros-jazzy-vision-msgs ros-jazzy-rqt-image-view ros-jazzy-rmw-fastrtps-cpp \
    python3-colcon-common-extensions python3-venv python3-pip python3-pytest \
    python3-numpy python3-scipy python3-opencv python3-yaml python3-pil python3-matplotlib python3-tk

echo "[2/3] 인식 노드 가상환경: ${VENV}"
if [[ ! -x "${VENV}/bin/python" ]]; then
    python3 -m venv --system-site-packages "${VENV}"
fi
"${VENV}/bin/pip" install --upgrade pip
"${VENV}/bin/pip" install -r "${ROOT}/requirements-perception.txt"

echo "[3/3] ROS 2 패키지 빌드 (저장소 루트, 인식 venv 파이썬으로 colcon 실행)"
cd "${ROOT}"
set +u
source /opt/ros/jazzy/setup.bash
source "${VENV}/bin/activate"
set -u
"${VENV}/bin/python" /usr/bin/colcon build --symlink-install

echo
echo "설치 완료. 실행 방법은 README.md '빠른 실행' 참고."
