<p align="center">
  <a href="https://rawmemory.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/record-for-agent-skill-banner-dark.png" />
      <source media="(prefers-color-scheme: light)" srcset="assets/record-for-agent-skill-banner-light.png" />
      <img src="assets/record-for-agent-skill-banner.png" alt="Record for Agent — Local Audio Skill (Raw Memory Family)" width="100%" />
    </picture>
  </a>
</p>

<h1 align="center">Record for Agent · Local Audio Skill</h1>

<p align="center">
  <strong>Zero-API offline transcription (SenseVoice-Small) &amp; dual-factor speaker diarization (3D-Speaker ONNX + LLM).</strong><br />
  Official voice companion skill in the <a href="https://github.com/rawmemory">Raw Memory</a> ecosystem.
</p>

<p align="center">
  <a href="https://apps.apple.com/app/id6831018336"><img src="https://img.shields.io/badge/App%20Store-Record%20for%20Agent%20(Free)-0D96F6?logo=apple&logoColor=white" alt="Download on the App Store" /></a>
  <a href="https://github.com/rawmemory/record-for-agent-skill/actions/workflows/ci.yml"><img src="https://github.com/rawmemory/record-for-agent-skill/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-brightgreen.svg" alt="License: MIT" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/security-SHA--256%20Verified%20%26%20Offline-2563eb.svg" alt="Security" /></a>
  <a href="https://rawmemory.app"><img src="https://img.shields.io/badge/ecosystem-Raw%20Memory-111111.svg" alt="Raw Memory" /></a>
</p>

<p align="center">
  <a href="#english">English</a> · <a href="#中文说明">简体中文</a> · <a href="https://github.com/rawmemory">Raw Memory Org</a> · <a href="https://github.com/rawmemory/raw-memory">Raw Memory Core</a> · <a href="https://apps.apple.com/app/id6831018336">App Store (Free)</a> · <a href="SECURITY.md">Security</a> · <a href="#反馈与-bug-收集--feedback--bug-reports">Feedback</a>
</p>

> **Turn your Apple Watch into a private AI voice memory pipe — no \$159 hardware pendant, no monthly subscription, zero third-party relay servers.**
> **把你的 Apple Watch 变成私人 AI 语音记忆入口——无需千元录音硬件挂件、免费无订阅、零第三方中转服务器。**
> 👉 **[Get Record for Agent free on the App Store (174 countries & regions)](https://apps.apple.com/app/id6831018336)**

---

## 中文说明

面向 **Antigravity / Codex / Claude Code / OpenClaw** 等本地 AI Agent 的开源配套 Skill：无需任何付费语音 API、无需 HuggingFace Token、无需显卡，一键离线消费 **[Record for Agent](https://apps.apple.com/app/id6831018336)** 同步的录音、重点标星（`markers`）、录制地点（`location`）与 14 天 Apple 健康心率/压力基线（`biometrics`）。

### 双因子说话人识别（声纹 + 大模型语境联合决策）
- **因子 1 · 零 API 声纹聚类**：`sherpa-onnx` + `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` 对 `>=1.2s` 纯净人声提取 512 维向量，采用平均连接余弦聚类（自动剔除 `<|BGM|>` 背景广告与短插话过切），并输出簇间相似度与跨天本地声纹匹配分；
- **因子 2 · LLM 语境判断 + 毫秒级重聚类**：语言模型先通读对话语境（称呼、问答轮次、独白 vs 多人讨论）判断真实人数 `K`，若与纯声纹结果有出入，可 `<0.1s` 执行 `recluster --num-speakers K` 直接在缓存向量上重聚，并用语境校验边界句；
- **跨天本地声纹记忆**：用户确认一次“这是我 / 某某”后执行 `enroll`，后续不同日期的录音自动识别同一说话人，全部数据只存本机 `~/.cache/record-for-agent/`。

### 零 API 开源模型栈（首次 `setup` 自动从官方 Release 拉取，共 ~203 MB）
- **原语言转写**：`sherpa-onnx` + `SenseVoice-Small (int8)` + `Silero-VAD`（原生支持中/英/日/粤/韩及中英混说，不擅自翻译，透出 `<|BGM|>` 等事件标签）
- **声纹特征提取**：`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`（~39.6 MB，**零 HF Token**）

### 快速上手（无需安装 Mac 伴侣）

在 iPhone 版 **Record for Agent** 开启 **iCloud 云盘** 后，录音会以 96 kbps `.m4a` + `.json` 直接同步到访达 **「iCloud 云盘 → Record for Agent → Recordings/YYYY-MM-DD/」**（同样兼容 Google Drive 与 WebDAV 目录）。

```bash
git clone https://github.com/rawmemory/record-for-agent-skill.git
cd record-for-agent-skill
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. 自检同步目录连接状态与全量覆盖范围（默认自动发现 iCloud 云盘目录；若用 Google Drive / WebDAV，请直接传 --dir）
python3 scripts/rfa_context.py check
# 将 check 返回的 scanned_dirs 固定到后续所有读盘命令，避免会话中途同步状态变化切换目录
RFA_DIR="<check 输出中的 scanned_dirs[0]>"

# 2. 一次性下载离线转写 + 声纹模型（~203 MB，来自 k2-fsa/sherpa-onnx 官方 Release）
python3 scripts/rfa_context.py setup

# 3. 离线原语言转写 + 3D-Speaker 声纹聚类（原文件只读，结果缓存于 ~/.cache/record-for-agent/）
python3 scripts/rfa_context.py transcribe --dir "$RFA_DIR" --limit 3

# 4. LLM 结合语境判断真实人数 K 后，毫秒级重聚类（无需重跑转写）
python3 scripts/rfa_context.py recluster --group <GROUP_ID_PREFIX> --num-speakers 2

# 5. 保存已确认说话人声纹，供后续跨天自动认人
python3 scripts/rfa_context.py enroll --group <GROUP_ID_PREFIX> --speaker "Speaker A" --name "我"

# 6. 导出含重点标星、心率基线与说话人标签的 Markdown
python3 scripts/rfa_context.py export --dir "$RFA_DIR" --limit 3
```

---

## English

A lightweight, zero-API, zero-HF-token Agent Skill (`SKILL.md` + Python CLI) for **Antigravity, Codex, Claude Code, and OpenClaw** to ingest, transcribe, run **Dual-Factor (Voiceprint + LLM Conversational Context) speaker diarization**, and analyze recordings captured with **[Record for Agent](https://apps.apple.com/app/id6831018336)** (free on the App Store for Apple Watch & iPhone).

### Dual-Factor Speaker Identification
- **Acoustic factor**: `3D-Speaker ERes2Net` ONNX (`sherpa-onnx`) extracts 512-d embeddings on clean speech turns (`>=1.2s`, excluding `<|BGM|>`), clusters via average-linkage cosine similarity, and matches against optional local cross-day voiceprints (`~/.cache/record-for-agent/voiceprints.json`).
- **Semantic factor**: The Agent reads conversational context (Q&A turns, direct address, monologue vs debate) to estimate speaker count `K`, runs instant sub-second `recluster --num-speakers K` on cached embeddings whenever needed, and fuses voiceprint scores with dialogue cues.
- **Read-only on source files**: Original sync directories are never modified.

### Usage (No Mac Companion Required)

Turn on **iCloud Drive** in **Record for Agent** on iPhone and your 96 kbps `.m4a` + `.json` recordings appear directly in **Finder → iCloud Drive → Record for Agent → Recordings/YYYY-MM-DD/** (also supports **Google Drive** and **WebDAV** folders via `--dir`).

```bash
git clone https://github.com/rawmemory/record-for-agent-skill.git
cd record-for-agent-skill
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Auto-discovers Finder -> iCloud Drive -> Record for Agent; pin check's scanned_dirs via --dir for subsequent reads
python3 scripts/rfa_context.py check
RFA_DIR="<scanned_dirs[0] from check output>"
python3 scripts/rfa_context.py setup
python3 scripts/rfa_context.py transcribe --dir "$RFA_DIR" --limit 3
python3 scripts/rfa_context.py recluster --group <GROUP_ID_PREFIX> --num-speakers 2
python3 scripts/rfa_context.py enroll --group <GROUP_ID_PREFIX> --speaker "Speaker A" --name "Me"
python3 scripts/rfa_context.py export --dir "$RFA_DIR" --limit 3
```

---

## Raw Memory Ecosystem

| Repository | Role | Description |
| :--- | :---: | :--- |
| **[rawmemory/record-for-agent-skill](https://github.com/rawmemory/record-for-agent-skill)** | Official Skill | Zero-API SenseVoice ASR + 3D-Speaker diarization for Apple Watch &amp; iPhone *(you are here)* |
| **[rawmemory/raw-memory](https://github.com/rawmemory/raw-memory)** | Core + App | Local-first personal memory engine, `Raw Memory.app`, CLI/MCP &amp; Touch ID Vault |
| **[rawmemory/awesome-personal-context](https://github.com/rawmemory/awesome-personal-context)** | Open Research | Strictly curated, human-reviewed catalog of 73+ pure Personal Context systems |

---

## 反馈与 Bug 收集 / Feedback & Bug Reports

我们非常欢迎任何关于 **Apple Watch / iPhone App** 或 **本地 Skill** 的体验反馈、吐槽、Bug 报告与功能建议（中英文皆可，哪怕一句话也非常有帮助）：

- 🐛 **反馈 Bug / Report a Bug**：[新建 Bug Issue](https://github.com/rawmemory/record-for-agent-skill/issues/new?template=bug_report.yml)
- 💡 **提功能建议 / Feature Idea**：[新建功能建议](https://github.com/rawmemory/record-for-agent-skill/issues/new?template=feature_request.yml)
- 💬 **随手聊聊体验 / Discussions & Quick Feedback**：[GitHub Discussions](https://github.com/rawmemory/record-for-agent-skill/discussions) · [一句话快速反馈](https://github.com/rawmemory/record-for-agent-skill/issues/new?template=feedback.yml)
- 📧 **邮件直联 / Direct Support**：[hi@rawmemory.app](mailto:hi@rawmemory.app) · [Raw Memory 官网](https://rawmemory.app) · [隐私政策](https://rawmemory.app/privacy)

`check` 的 `restricted_segments_excluded` 仅报告本次扫描排除的片段数。任一已选目录把同一 ID 标为仅本机、未知隐私级别或不可共享时，该 ID 的所有副本都不会进入新发现的会话。旧版未携带级别的清单仍可读取。此检查不会清理另存的历史缓存或已交付的导出文件。

> 🔒 **隐私提示**：反馈问题时请勿上传真实个人录音或云盘凭据；如需附带排查信息，可在 iPhone App「设置 → 日志与诊断」一键导出脱敏诊断信息。
