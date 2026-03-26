# 症状-药物信号挖掘系统

从电子病历中自动提取症状变化与用药的时序关联，构建科室级药物不良反应信号知识图谱，生成可疑信号报告供药剂科核实。

## 项目简介

**症状-药物信号挖掘系统**（Symptom-Drug Signal Miner）是一款面向医院药剂科、信息科和临床研究的数据分析工具。系统通过分析 HIS 给药记录和电子病历文本，自动挖掘药物与症状之间的关联信号，帮助药师快速识别潜在的药品不良反应。

### 核心功能

- **症状实体抽取**：从病历文本中自动提取症状描述（支持 LLM 智能抽取 + 规则关键词兜底）
- **时序因果分析**：基于给药时间与症状出现时间的时序关系，判断药物-症状关联强度
- **统计信号检测**：采用 PRR（比例报告比）和 BCPNN（贝叶斯可信区间）双算法交叉验证
- **知识图谱构建**：按科室构建药物-症状知识图谱，支持可视化导出
- **信号报告生成**：自动生成科室级信号排行榜和可疑信号详细报告

### 适用场景

- 药剂科日常药品不良反应监测
- 临床科室药物安全自查
- 医院质控部门药物相关指标分析
- 临床研究药物信号挖掘

## 技术栈

- **Python**：数据处理、NLP 因果抽取、统计信号检测、知识图谱构建
- **Node.js/TypeScript**：CLI 交互界面封装
- **LLM API**：OpenAI GPT / Anthropic Claude（支持 .env 配置）

## 快速开始

### 环境要求

- Python 3.9+
- Node.js 16+（可选，用于 CLI 封装）

### 安装依赖

```bash
# Python 依赖
pip install -r requirements.txt

# Node.js CLI 封装依赖（可选）
npm install
```

### 安装 CLI 命令行工具（可选）

安装 Node.js 依赖后，可以将 `sdsm` 命令全局链接：

```bash
npm link
```

安装后即可使用 `sdsm` 命令代替 `python -m src.cli.main`：

```bash
# 全流程分析
sdsm all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --output-graph

# 仅抽取症状
sdsm extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --no-llm

# 信号检测
sdsm detect --judgments output/judgments.json --method prr
```

### 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入您的 API Key
```

### 使用示例

#### 全流程分析

```bash
python -m src.cli.main all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json
```

#### 仅抽取症状和因果关系

```bash
python -m src.cli.main extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json
```

#### 仅进行统计信号检测

```bash
python -m src.cli.main detect --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json
```

#### 生成报告

```bash
python -m src.cli.main report --output-report signal_report.md
```

#### 导出知识图谱

```bash
python -m src.cli.main all --output-graph knowledge_graph.png
```

## 输入数据格式

### HIS 给药记录（CSV）

| 患者ID | 药物名称 | 给药时间 | 剂量 | 科室 |
|--------|----------|----------|------|------|
| P001 | 阿司匹林 | 2024-01-15 08:00 | 100mg | 心内科 |

### 电子病历（JSON）

```json
{
  "patient_id": "P001",
  "admission_time": "2024-01-14",
  "discharge_time": "2024-01-20",
  "chief_complaint": "胸闷、胸痛3天",
  "present_illness": "患者3天前开始出现胸闷，伴胸痛...",
  "progress_notes": ["入院后给予阿司匹林100mg QD...", "患者诉恶心..."],
  "lab_results": [...]
}
```

## 示例数据说明

`data/` 目录包含用于演示全流程的模拟数据：

| 文件 | 说明 | 记录数 |
|------|------|--------|
| `sample_his_drugs.csv` | 模拟 HIS 给药记录 | 50条记录，10个患者，5种药物 |
| `sample_emr_records.json` | 模拟电子病历文本 | 10个患者的完整病历 |
| `sample_lis_results.csv` | 模拟 LIS 检验结果 | 40条检验记录 |

### 示例数据覆盖的科室和药物

- **心内科**：阿司匹林、氯吡格雷、单硝酸异山梨酯、阿托伐他汀
- **消化内科**：奥美拉唑、甲氧氯普胺、法莫替丁、铝碳酸镁
- **呼吸内科**：阿莫西林、氨溴索、布洛芬
- **内分泌科**：二甲双胍、格列齐特
- **泌尿外科**：头孢克肟、左氧氟沙星、坦索罗辛
- **精神科**：奥氮平
- **肿瘤科**：顺铂、5-氟尿嘧啶、托烷司琼
- **感染科**：青霉素、地塞米松
- **皮肤科**：氯苯那敏、炉甘石洗剂、氯雷他定

### 使用示例数据运行

```bash
# 全流程分析
python -m src.cli.main all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json

# 指定LIS数据
python -m src.cli.main extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --lis-data data/sample_lis_results.csv
```

## 输出说明

### 信号报告（Markdown）

- 科室信号排行榜
- 强信号 Top10 列表
- 每个信号的详细分析（背景、可能机制、核实建议）

### 知识图谱（PNG）

- 节点：药物（圆形）、症状（方形）
- 边：关联强度（边宽度/颜色）
- 按科室分色区分

## 项目结构

```
symptom-drug-signal-miner/
├── README.md
├── .gitignore
├── requirements.txt
├── package.json          # 可选：Node.js CLI 封装
├── buymeacoffee.png      # 打赏图片
├── data/
│   ├── sample_his_drugs.csv
│   ├── sample_emr_records.json
│   └── sample_lis_results.csv
└── src/
    ├── data/             # 数据加载模块
    │   ├── his_loader.py
    │   ├── emr_loader.py
    │   └── timeline_builder.py
    ├── nlp/              # NLP 处理模块
    │   ├── symptom_extractor.py
    │   ├── symptom_keywords.py
    │   └── causal_extractor.py
    ├── stats/            # 统计信号检测
    │   └── signal_detector.py
    ├── graph/            # 知识图谱
    │   ├── knowledge_graph.py
    │   └── visualizer.py
    ├── report/           # 报告生成
    │   ├── department_summary.py
    │   └── signal_narrative.py
    └── cli/              # 命令行入口
        └── main.py
```

## 算法说明

### PRR（比例报告比）

$$PRR = \frac{a/c}{b/d}$$

- a：目标药物与症状同现数
- b：目标药物与症状不伴数
- c：其他药物与症状同现数
- d：其他药物与症状不伴数

信号分级：PRR ≥ 4 且 χ² ≥ 4 为强信号

### BCPNN（贝叶斯可信区间递进）

$$IC = log_2 \frac{P(药物, 症状)}{P(药物)P(症状)}$$

- IC > 0 且 E > 2 为强信号

## 注意事项

- 本工具仅供辅助参考，最终判断需由专业药师核实
- 统计信号≠确认因果，仅提示需要进一步关注
- LLM 抽取结果受模型能力影响，建议结合规则引擎结果综合判断
- 请确保数据脱敏后再进行分析

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
