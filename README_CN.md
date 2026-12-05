# macrdp（iPad / iPhone 原生触控 + Apple Silicon Retina 深度增强版）

基于上游 [clintcan/macrdp](https://github.com/clintcan/macrdp) 定制优化，专为使用 **iPad / iPhone（微软 Windows App）远程控制 Apple Silicon Mac（M1 / M2 / M3 / M4，支持最新 macOS 26 / 27）** 打造原厂级高刷、像素级无损清晰与原生多点触控体验。

## ✨ 本分支核心增强特性

1. **`MS-RDPEI` 完整原生多点触控 + Apple Pencil 手写笔引擎（`src/rdpei.rs`）**
   * **单指手势**：轻点左键、双击、长按 500ms 实时触发右键菜单、滑动无级惯性像素滚动（`60Hz` 动量衰减）、微按 180ms 后直接拖拽窗口/选区。
   * **双指手势**：双指轻点右键、双指平滑滚动、双指无级捏合缩放（`NSEvent.magnify`）与旋转（`NSEvent.rotate`）。
   * **三指 Mac 原生触控板手势**：三指左右滑直接切换 macOS 桌面与全屏应用空间（Spaces）、三指上滑调度中心（Mission Control）、三指下滑显示桌面。
   * **窗口左上角红绿灯触控磁吸**：基于 Accessibility Voronoi 最近中心吸附，手指轻点窗口左上角关闭/最小化/全屏按钮百发百中。
   * **Apple Pencil 原生支持**：支持悬停光标（Hover）、`1024` 级压感、X/Y 倾角、笔杆侧键与橡皮擦识别，书写时自动防手掌误触。
2. **`MS-RDPEGFX RemoteFX Progressive` + `ClearCodec` 无损文字管线（`src/progressive_egfx.rs`）**
   * 解决 iOS / iPadOS 版 Windows App 禁用 H.264（`AVC_DISABLED`）回退旧版位图卡顿的问题。
   * **零拷贝 + 硬件脏矩形直通**：直接引用 ScreenCaptureKit `CVPixelBuffer` 与系统级像素脏矩形（省去每帧 ~22 MB 内存拷贝），单图块增量更新仅需 **`~19 µs`**。
   * **Apple Silicon `aarch64` NEON SIMD + 常驻高优线程池**：全屏 `2720×2038` Retina 重绘耗时低至 **`~6 ms`（理论 164 fps）**，画面静止 200ms 后自动通过 `ClearCodec` 升级为 **100% 像素级数学无损 RGB**。
3. **AirPlay 级无线低延迟网络栈与硬件 AAC 音频**
   * 自动为连接开启 macOS `SO_NET_SERVICE_TYPE = NET_SERVICE_TYPE_RV`（Wi-Fi WMM 多媒体高优先级队列）与 `TCP_NOTSENT_LOWAT = 256 KiB` 防缓冲区积压，局域网排队延迟低至 **`1~3 ms`**。
   * 开启 AudioToolbox 硬件 **AAC-LC `128 kbps`** 音频编码，节省 90% 音频带宽。

---

## 🚀 朋友 1 分钟免编译一键安装指南（Apple Silicon Mac）

无需安装 Rust 或 Xcode 开发环境，直接下载编译好的 `.dmg` 即可使用：

### 第 1 步：下载并运行一键安装向导
1. 前往本仓库 **[Releases 页面](../../releases/latest)** 下载最新的 `macrdp-0.14.0-apple-silicon.dmg`。
2. 双击打开 `.dmg` 镜像，直接双击运行里面的 **`一键安装配置 (Setup).command`**。
   * 脚本会自动将 `macrdp.app` 和菜单栏面板 `macrdpController.app` 安装到 `/Applications`，自动清除 macOS Gatekeeper 隔离标记（不会弹“已损坏/无法验证开发者”），引导你将 Mac 登录密码安全存入系统钥匙串，并写入全套 iPad Retina + 触控最佳配置与后台自启服务。

### 第 2 步：开启系统隐私授权（仅首次需要）
安装脚本会自动打开 **系统设置 → 隐私与安全性**，请在以下两项中打开 **`macrdp`** 的开关：
1. **录屏与系统录音 (Screen & System Audio Recording)**
2. **辅助功能 (Accessibility)**

打开开关后，点击屏幕顶部菜单栏的显示器小图标（**macrdp Controller**）选择 **Restart**，或在终端执行一次：
```bash
launchctl kickstart -k gui/$(id -u)/com.clintcan.macrdp
```

### 第 3 步：在 iPad / iPhone 上连接
1. 在 App Store 下载安装微软官方 **[Windows App Mobile](https://apps.apple.com/app/windows-app-mobile/id714464092)**。
2. 点击右上角 `+` → **添加电脑 (Add PC)**：
   * **电脑名称**：填入安装脚本末尾提示的 `局域网IP:3389`（例如 `192.168.1.10:3389`）
   * **用户账户**：填入这台 Mac 的系统用户名与开机密码
   * **显示设置**：开启 **「针对 Retina 显示器优化 (Optimize for Retina displays)」**，并在连接后于左侧工具栏切换为 **触控模式（手指图标）** 即可享受原生多点触控手势！

---

## 🛠 从源码编译（开发者）

```bash
git clone https://github.com/de1ta01823-code/macrdp.git
cd macrdp
./packaging/make-app.sh
./gui/make-tray-app.sh
./packaging/setup-macrdp.command
```
