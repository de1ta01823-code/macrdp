#!/bin/bash
# 一键安装与配置 macrdp（专为 iPad / iPhone Windows App 原生触控 + Retina 优化版）
set -euo pipefail

echo "========================================================"
echo "  macrdp 一键安装向导 (Apple Silicon Retina + 原生触控版)"
echo "========================================================"
echo ""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="$(id -un)"
UID_NUM="$(id -u)"
LABEL="com.clintcan.macrdp"
SUPPORT_DIR="$HOME/Library/Application Support/macrdp"
CONFIG_FILE="$SUPPORT_DIR/config.env"
PLIST_DIR="$HOME/Library/LaunchAgents"
PLIST_FILE="$PLIST_DIR/$LABEL.plist"

# 1. 若从 DMG 内直接双击运行，自动拷贝 App 到 /Applications
if [ -d "$SCRIPT_DIR/macrdp.app" ] && [ "$SCRIPT_DIR" != "/Applications" ]; then
    echo "==> [1/5] 正在安装 macrdp.app 到 /Applications ..."
    rm -rf "/Applications/macrdp.app"
    cp -R "$SCRIPT_DIR/macrdp.app" "/Applications/macrdp.app"
    if [ -d "$SCRIPT_DIR/macrdpController.app" ]; then
        rm -rf "/Applications/macrdpController.app"
        cp -R "$SCRIPT_DIR/macrdpController.app" "/Applications/macrdpController.app"
    fi
elif [ ! -d "/Applications/macrdp.app" ]; then
    echo "错误：未找到 macrdp.app，请先将 macrdp.app 拖入 Applications 文件夹后再运行本脚本。" >&2
    exit 1
else
    echo "==> [1/5] 检测到 /Applications/macrdp.app 已就位"
fi

# 2. 清除 macOS 下载隔离属性 (Gatekeeper Quarantine)，避免“无法验证开发者/已损坏”弹窗
echo "==> [2/5] 正在清除 macOS Gatekeeper 隔离标记..."
xattr -cr "/Applications/macrdp.app" 2>/dev/null || true
if [ -d "/Applications/macrdpController.app" ]; then
    xattr -cr "/Applications/macrdpController.app" 2>/dev/null || true
fi

# 3. 将当前 Mac 登录密码存入本机钥匙串（供后台 RDP 认证使用，不明文落盘）
echo "==> [3/5] 配置 RDP 登录认证密码（对应当前 Mac 用户名: $USER_NAME）"
if security find-generic-password -s macrdp -a "$USER_NAME" >/dev/null 2>&1; then
    read -r -p "    检测到钥匙串中已有 macrdp 密码，是否重新设置？[y/N]: " RESET_PW
else
    RESET_PW="y"
fi

if [[ "${RESET_PW:-n}" =~ ^[Yy]$ ]]; then
    while true; do
        read -r -s -p "    请输入这台 Mac 的开机登录密码（输入时不显示）: " MAC_PW
        echo ""
        if [ -n "$MAC_PW" ]; then
            security add-generic-password -U -s macrdp -a "$USER_NAME" -w "$MAC_PW"
            unset MAC_PW
            echo "    ✓ 密码已安全存入 macOS 登录钥匙串"
            break
        fi
        echo "    密码不能为空，请重试。"
    done
fi

# 4. 生成针对 iPad / iPhone Windows App 深度优化的默认配置（若尚不存在）
echo "==> [4/5] 检查配置文件 $CONFIG_FILE ..."
mkdir -p "$SUPPORT_DIR" "$HOME/Library/Logs" "$PLIST_DIR"
if [ ! -f "$CONFIG_FILE" ]; then
    cat > "$CONFIG_FILE" <<'EOF'
# Optimized for iPadOS / iOS Windows App -> Apple Silicon Mac
BIND="0.0.0.0:3389"
USE_KEYCHAIN=1

# Video & Low-Latency Transport
ENABLE_H264=1
BITRATE=12
ADAPTIVE_BITRATE=1
H264_MAX_UNACKED_FRAMES=4
ENABLE_UDP_MULTITRANSPORT=1
UDP_MIGRATE_EGFX=1

# Audio & Clipboard
ENABLE_AAC=1
RICH_CLIPBOARD=1

# Display: Dynamic Retina HiDPI Virtual Display matching client screen
VIRTUAL_DISPLAY=1
PRIMARY_MODE=none
VD_WIDTH=1920
VD_HEIGHT=1080
VD_HIDPI=auto
RESTORE_WINDOWS_ON_DISCONNECT=1
MAIN_DISPLAY_WHILE_CONNECTED=1

# Native Multi-Touch & Shortcuts
ENABLE_TOUCH=1
TOUCH_SINGLE_FINGER=scroll
APP_SWITCHER_HUD=1
UNMINIMIZE=1
MAP_CTRL_TO_CMD=0
REVERSE_SCROLL=0

# Diagnostics
STATS_ENDPOINT=1
EXTRA_FLAGS=""
EOF
    chmod 600 "$CONFIG_FILE"
    echo "    ✓ 已写入 iPad Retina + 原生多点触控 + AAC 低延迟默认配置"
else
    echo "    ✓ 保留已有配置文件"
fi

# 5. 注册并启动 LaunchAgent 后台自启服务
echo "==> [5/5] 注册并启动 macrdp 后台服务..."
cat > "$PLIST_FILE" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>EnvironmentVariables</key>
    <dict>
        <key>RUST_LOG</key>
        <string>info</string>
    </dict>
    <key>KeepAlive</key>
    <true/>
    <key>Label</key>
    <string>$LABEL</string>
    <key>ProcessType</key>
    <string>Interactive</string>
    <key>ProgramArguments</key>
    <array>
        <string>/Applications/macrdp.app/Contents/MacOS/macrdp</string>
        <string>--config</string>
        <string>$CONFIG_FILE</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardErrorPath</key>
    <string>$HOME/Library/Logs/macrdp.err.log</string>
</dict>
</plist>
PLIST

launchctl bootout "gui/$UID_NUM/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$UID_NUM" "$PLIST_FILE"
launchctl kickstart -k "gui/$UID_NUM/$LABEL"

LOCAL_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo '<本机局域网IP>')"

echo ""
echo "========================================================"
echo "  🎉 安装完成！最后一步（首次必做系统授权）："
echo "========================================================"
echo "1. 请在「系统设置 → 隐私与安全性」中开启以下两项里的 macrdp："
echo "   • 录屏与系统录音 (Screen & System Audio Recording)"
echo "   • 辅助功能 (Accessibility)"
echo "2. 授权开关打开后，在终端执行一次重启生效："
echo "   launchctl kickstart -k gui/$UID_NUM/$LABEL"
echo ""
echo "3. 在 iPad / iPhone 下载微软「Windows App」，新建 PC 连接："
echo "   • 电脑名称 (IP): $LOCAL_IP:3389"
echo "   • 用户名: $USER_NAME"
echo "   • 显示设置中建议开启「针对 Retina 显示器优化」"
echo "========================================================"

# 自动帮用户唤起系统设置隐私页与菜单栏控制器
open "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture" 2>/dev/null || true
if [ -d "/Applications/macrdpController.app" ]; then
    open "/Applications/macrdpController.app" 2>/dev/null || true
fi
read -r -p "按回车键退出安装向导..." _
