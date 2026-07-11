# RoadInsight 部署与答辩运行指南

RoadInsight 是本项目的比赛展示端。它支持图片、视频和摄像头输入，实时展示目标数量、FPS、推理延迟与置信度，并可保存检测快照、导出 CSV/JSON 巡检报告。

## 1. 本机一键启动

建议使用 Python 3.10-3.12。在 Windows PowerShell 中执行：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\start_demo.ps1
```

首次运行会创建 `.venv` 并安装演示端依赖。指定正式模型：

```powershell
.\start_demo.ps1 -Weights .\weights\best.pt
```

也可以直接启动：

```powershell
pip install -r requirements-demo.txt
python app.py --weights .\weights\best.pt
```

模型查找顺序为命令行 `--weights`、环境变量 `ROADMARK_WEIGHTS`、正式训练输出、`weights/best.pt`、内置 YOLO26 基线。界面显示“演示模型”时，只能说明软件链路可运行，不能把检测结果作为路面标线缺失实验结论。

## 2. 生成 Windows 便携版

先完成一次本机启动，再执行：

```powershell
.\build_windows.ps1 -Weights .\weights\best.pt
```

产物位于 `dist\RoadInsight\RoadInsight.exe`。答辩电脑无需安装 Python，复制整个 `RoadInsight` 目录即可运行。

## 3. GitHub 自动构建

仓库的 `Build RoadInsight for Windows` 工作流会在演示端代码更新后执行测试并构建 Windows 便携版。也可在 GitHub 的 Actions 页面手动运行，完成后下载 `RoadInsight-Windows` artifact。

GitHub Actions 当前使用仓库中的 `yolo26n.pt` 验证完整链路。正式答辩包应在本机用人工复核数据训练出的 `best.pt` 重新构建。

## 4. 答辩前检查

1. 将正式权重放到 `weights\best.pt`，启动后确认界面不再显示“演示模型”。
2. 准备一张典型图片、一段 20-40 秒短视频，并提前验证摄像头权限。
3. 断网运行一次，确认模型、视频和字体均不依赖网络。
4. 导出一次快照和 CSV 报告，确认目标目录可写。
5. 保留源码启动和便携版两种方案，现场优先使用便携版。

## 5. 数据与结果边界

当前仓库包含的通用 YOLO26 权重只用于验证软件运行。只有使用真实路面标线缺失标注训练、经过独立验证集评估的权重，才能用于项目指标、论文结论和正式答辩陈述。
