<div align="center">
<img src="docs/assets/localmind-logo.png" alt="LocalMind" width="80" height="80">

# LocalMind
**在 Windows 上搜索本地文件、微信消息和聊天附件。**
</div>

## 前言

你是否经常要找一份文件，却记不清它存在哪个目录？

你是否只记得文档里的一句话，或大概的主题，却忘了文件名？

群里发过几版报价单，名字都差不多，却只记得领导发文件时说的那句「尾款改到月底」？

**LocalMind 是一款面向中文用户的 Windows 本地文件搜索工具。**

该项目为demo版本 欢迎大家使用 LocalMind，有问题可以提 Issue，也欢迎提交 PR 共同改进项目。

## 目录

- [快速开始](#快速开始)
- [微信资料检索](#微信资料检索)
  - [使用 Wuuud 导出](#使用-wuuud-导出)
  - [使用 WeFlow Alpha 导出](#使用-weflow-alpha-导出)（仅限已有用户）
  - [搜索与更新](#搜索与更新)
- [怎样搜索](#怎样搜索)
- [常见问题](#常见问题)
- [隐私与存储](#隐私与存储)
- [安全说明](#安全说明)
- [开发与验证](#开发与验证)
- [致谢与许可](#致谢与许可)
- [免责声明](#免责声明)

## 快速开始

1. **启动。** 从[Releases](https://github.com/CaptainfishA/LocalMind/releases)下载最新版，完整解压 `LocalMind-<版本>-windows-x64.zip` 后运行 `LocalMind.exe`。对于开发者，在 Windows 10/11 x64 上[从源码运行](#开发与验证)。
2. **添加资料。** 找本地文件，在「本地文件」中添加一个常用文件夹并点「更新索引」。找微信附件，则从「微信资料」开始，无需扫描全盘。
3. **找第一份文件。** 打开「搜索」，输入你记得的词。选中结果可看命中片段、聊天上下文或文件预览，再打开文件或所在目录。

支持 TXT、Markdown、CSV、DOCX、XLSX、PPTX、PDF、PNG 和 JPEG。索引和搜索在本机进行；首次使用 OCR 或语义模型可能需要联网下载模型。

![LocalMind 搜索与文件预览，使用合成演示资料](docs/assets/search-preview.png)

## 微信资料检索

第一次导入，建议用 Wuuud。已经在用 WeFlow Alpha 的用户可以沿用自己的工具。同一批聊天选一种方式即可；从不同来源导入的记录会分开保存。

### 使用 Wuuud 导出

LocalMind 直接读取 Wuuud 导出的文件夹，无需配置 API 或 Token。已有导出目录可直接跳到[在 LocalMind 导入](#在-localmind-导入)。

1. 安装并打开 Wuuud，点开任意一个会话，再点击聊天窗口右上角形似下载按钮的图标，进入导出界面。[下载 Wuuud](https://github.com/LifeArchiveProject/WeChatDataAnalysis/releases)
2. 勾选需要检索的单聊和群聊，选好日期范围。建议避免选择所有的会话和群聊；尽量跳过涉密或严重涉及个人隐私的会话（导出为明文）。
3. 按下表设置选项并导出，记下保存位置，稍后在 LocalMind 中选择导出的文件夹。

| 选项 | 建议 |
| --- | --- |
| 文件格式 | 选 **JSON**。 |
| 输出方式 | 选 **增量目录**，关闭隐私模式。ZIP 全量和账号归档不能从这个入口导入。 |
| 消息类型 | 找文档时，勾选 **文件、文本、引用、聊天记录**，并保留文件副本。「聊天记录」指合并转发。 |
| 图片 | 需要找图片或搜索图中文字时，勾选 **图片** 并保留图片副本；只找文档可以不选。 |

#### 在 LocalMind 导入

1. 打开「微信资料 → 离线导入 → 导入 Wuuud 目录」。选择窗口只显示文件夹。
2. 导出文件下应有 `导出文件位置\微信聊天记录_wxid_XXX` ，选中 **`微信聊天记录_wxid_XXX`**，并点击「选择文件夹」。`wxid_XXX` 对应你导出的微信账号。如果上一级只有一个这样的导出目录，也可以直接选上一级。
3. 目录中有多个会话时，LocalMind 会打开「选择导入会话」，可按需选择导入。目录中只有一个会话时会直接导入。

文档默认提取正文。图片默认只记录位置，要搜图里的字，再勾选「图片文字（OCR）」。导入后可以关闭 Wuuud，但务必保留整个导出目录。

![微信资料页：离线导入、附件筛选与文件定位，使用合成演示资料](docs/assets/wechat-import.png)

### 使用 WeFlow Alpha 导出

**由于该软件暂停更新，此方式仅限已有 [WeFlow](https://github.com/hicccc77/WeFlow) or [Alpha](https://github.com/xunchahaha/alpha-releases) 的用户。** 可以按会话导出文件，也可以继续使用本机同步，两种做法不必同时配置。

- **导出文件：** 在 Alpha 导出会话时，格式选 **ChatLab JSON** 或 **ChatLab JSONL**，不要选普通 JSON。然后在 LocalMind 打开「微信资料 → 离线导入 → 导入 ChatLab」，选择文件，填写账号标签和会话名称。这一步不需要 Token。交换文件里可能只有附件名称，没有可打开的副本。[Alpha 支持的导出格式](https://github.com/xunchahaha/alpha-releases/blob/v0.3.5/docs/api/http-api.md#导出会话)
- **本机同步：** 不想每次另存文件，可以在 Alpha 的「设置 → 接口与集成」开启[本机 HTTP API](https://github.com/xunchahaha/alpha-releases/blob/v0.3.5/docs/api/http-api.md#开启)。保持 Alpha 运行，在 LocalMind 的「微信资料 → Alpha 同步」填入 Token，点「连接」，选好时间范围，再点「一键建立索引」并确认会话。

### 搜索与更新

找文件，在搜索页选 **微信附件**。记得文件里写了什么，匹配依据就选「文件正文」；记得别人发文件时说了什么，就选「聊天线索」。选中结果后，右侧可以核对命中片段和相关对话。只想找某句话，则选 **微信消息**。要按大意搜索新导入的资料，先到「微信资料 → 已索引会话」点「更新本地语义索引」。

| 资料来源 | 有新消息时怎么更新 |
| --- | --- |
| Wuuud 增量目录 | 先在 Wuuud 更新原导出目录，再在 LocalMind 点「更新上次导入」。它只更新上次选中的会话。要加入新会话，或目录搬了家，重新点「导入 Wuuud 目录」。缩小范围不会删除已导入的历史。 |
| Alpha 导出的 ChatLab 文件 | 将同一会话重新导出到原文件路径，再点「导入 ChatLab」。换路径导入会被视为另一个来源。 |
| Alpha 本机同步 | 在「Alpha 同步」点「更新所选索引」。也可以在首次索引完成后开启「自动更新（5 分钟）」；同步期间保持 Alpha 运行。 |

## 怎样搜索

| 你记得什么 | 可以这样找 |
| --- | --- |
| 文件名、编号、原文 | 用「关键词」，例如一个报价编号。 |
| 大意，但记不清原话 | 建好语义索引后用「综合」或「语义」，再看结果中的命中片段。 |
| 同事发附件时说的话 | 范围选「微信附件」，把匹配依据限定为聊天线索。点开聊天记录，可看引用、回复及附近消息。 |
| 一句话肯定写在文件里 | 把匹配依据限定为文件正文。PDF 页码、表格工作表及已完成的 OCR 可以帮助定位。 |

排序分只用于比较本次查询中的结果，不表示正确概率。文件预览便于核对内容；Office 预览不保证保留原排版。

## 常见问题

**为什么更新索引和搜索很慢？** 请选择一个或多个常用目录并建立索引，如“下载”、“文档”等，不建议直接索引整个系统盘。

**为什么能搜到附件，却打不开？** 聊天里有文件名，不一定还有文件副本。Wuuud 用户可查看「导入明细」，补导缺失或校验不符的文件后再更新。手头已有原文件，也可以在附件列表选中记录，点「关联本地文件」。LocalMind 不会仅凭同名认定是同一份文件。

**为什么附件能打开，却搜不到正文？** 老式 Office 文件、压缩包等可能只能定位。单个文件超过 50 MiB 不提取正文，已校验的导出副本最多支持 2 GiB。扫描 PDF 和图片需要 OCR；未能解析的转发子项会保留摘要或提示。

**很大的聊天导出能用吗？** 当前支持 Wuuud 非匿名 v1 JSON 增量目录；每个会话最多 10 万条消息，单个消息 JSON 和规范化正文各限 128 MiB。建议先选几个有代表性的会话。任务可暂停，重试保留已完成的会话。

## 隐私与存储

- 只处理所选目录和会话；不修改原文件，不发送微信消息。Alpha Token 仅在当前进程内存中保留。
- 索引默认位于 `%LOCALAPPDATA%\LocalMind\localmind.db`，其中的聊天及可搜索正文是**明文**。请像保管导出文件一样保管索引。
- 模型缓存默认位于 `%LOCALAPPDATA%\LocalMind\models`，可在「索引与模型」更换路径或清理。更换位置不会搬移旧缓存。
- 在「隐私与数据」清空索引也会停止目录监控与微信自动同步，不会删除原文件或导出副本。微信中的删除、撤回不会自动传播到离线索引。

## 安全说明

- **只选有权处理的资料。** 导入自己的文件和聊天记录，或已获明确授权的资料。群聊里常有其他人的联系方式和工作文件；能在群里看到，不等于可以转交或公开。
- **把索引当作原文保管。** 索引以明文保存聊天和文件正文片段。不要把索引、微信导出目录或附件缓存放进公共共享目录。提交 Issue 时，请用虚构样例复现问题，不要上传真实索引或聊天记录；截图也要遮住姓名、群名和文件路径。
- **LocalMind 不需要微信密码或数据库密钥。** 它不解密微信数据库。离线导入不需要 Token；使用 Alpha 本机同步时，只在「微信资料 → Alpha 同步」填写访问令牌，不要把它发给他人。若已泄露，请在 Alpha 中更换令牌。
- **索引不能代替备份。** 请单独备份重要原件。若某个附件只在导出目录或缓存里还有一份，先另存，再删除目录或清理缓存。即使还能搜到聊天里的文件名，也不能靠索引还原附件。

## 开发与验证

项目使用 Python 3.13 和 PySide6。建议在项目根目录创建独立 Conda 环境：

```powershell
conda env create -f environment.yml
conda activate localmind-demo
localmind
```

已有环境可用 `python -m pip install --no-deps --no-build-isolation --no-index -e .` 刷新当前源码版本。若 Windows 锁住了启动程序，先关闭 LocalMind。便携包提示缺少运行库时可安装 [Microsoft Visual C++ x64 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)。

```powershell
python -m pytest
python benchmarks/preview_desktop.py --interactive
localmind-index search "年度预算" --no-rerank
```

[真实导出抽检工具](benchmarks/verify_wuuud_export.py)在临时数据库中验证指定会话的导入、重复更新、检索和附件定位，只输出统计与排名。桌面预览用合成资料。打包步骤见[发布指南](RELEASING.md)。

## 致谢与许可

感谢 [Wuuud](https://github.com/Wuuud-ai/Wuuud)、[WeChatDataAnalysis](https://github.com/LifeArchiveProject/WeChatDataAnalysis) 和 [WeFlow Alpha](https://github.com/xunchahaha/alpha-releases) 对微信资料留存工具的贡献。

LocalMind 自有代码采用 [GNU AGPL-3.0-only](LICENSE)。[桌面图标](src/localmind/desktop/assets/icons/LICENSE)、模型和第三方软件各自适用其原许可。

## 免责声明

LocalMind 是独立开发的非官方开源项目，与腾讯及其关联公司不存在隶属、授权或合作关系。支持 Wuuud 的导出格式或 WeFlow Alpha 的接口，不代表获得这些项目的官方认可。文中涉及的名称和商标归各自权利人所有。

使用本项目不会赋予你访问他人文件、账号或聊天记录的权利。请在授权范围内使用资料，并遵守适用法律法规、平台规则、软件许可及保密义务。

微信版本、第三方导出格式或本机接口发生变化后，可能出现导入不完整、同步中断或附件无法定位。需要核对金额、日期或发言人时，请以原文件、原始聊天记录为准。

本项目按现状提供，不保证检索结果准确、完整，也不保证第三方接口持续可用。有关担保与责任限制，见[项目许可证](LICENSE)第 15 至 17 条；本说明不排除适用法律规定不得免除的责任。
