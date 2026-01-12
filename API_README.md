# 舆情分析 API 使用文档

## 📋 概述

这是一个基于 PandasAI 和 Qwen 的舆情数据分析 API，可以对接 Excel 数据文件进行智能分析。

## 🚀 快速启动

### 1. 启动 API 服务器

在命令行中执行：

```bash
# 激活虚拟环境
pandas-ai_env\Scripts\activate

# 启动服务器
python api_server.py
```

服务器将在 `http://localhost:8004` 启动

### 2. 访问 API 文档

启动后，在浏览器中访问：
- **Swagger UI (交互式文档)**: http://localhost:8004/docs
- **ReDoc (美观文档)**: http://localhost:8004/redoc

## 📡 API 端点

### 1. 健康检查

```
GET /health
```

**响应示例**：
```json
{
  "status": "healthy",
  "service": "sentiment-analysis-api"
}
```

### 2. 执行舆情分析

```
POST /analyze
```

**请求参数**：

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| excel_path | string | 是 | Excel 文件的完整路径 |
| user_query | string | 否 | 自定义分析需求（不提供则使用默认模板） |
| api_key | string | 否 | Qwen API Key（不提供则使用环境变量） |

**请求示例**（使用默认分析模板）：

```json
{
  "excel_path": "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx"
}
```

**请求示例**（自定义分析需求）：

```json
{
  "excel_path": "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx",
  "user_query": "请分析该品牌的正负面情绪比例，并找出最热门的3条内容"
}
```

**响应示例**：

```json
{
  "success": true,
  "data": {
    "type": "string",
    "value": "生成的舆情分析报告内容..."
  },
  "query": "分析任务的内部指令..."
}
```

## 🔧 使用示例

### 使用 cURL

```bash
# 默认分析
curl -X POST "http://localhost:8004/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "excel_path": "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx"
  }'

# 自定义分析
curl -X POST "http://localhost:8004/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "excel_path": "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx",
    "user_query": "分析正负面情绪分布"
  }'
```

### 使用 Python (requests)

```python
import requests
import json

# API 地址
url = "http://localhost:8004/analyze"

# 请求数据
data = {
    "excel_path": "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx",
    # "user_query": "你的自定义分析需求",  # 可选
    # "api_key": "你的API密钥"  # 可选
}

# 发送请求
response = requests.post(url, json=data)

# 处理结果
if response.status_code == 200:
    result = response.json()
    print("分析成功！")
    print(json.dumps(result, ensure_ascii=False, indent=2))
else:
    print(f"请求失败: {response.status_code}")
    print(response.text)
```

### 使用 JavaScript (fetch)

```javascript
const url = "http://localhost:8000/analyze";

const data = {
  excel_path: "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx",
  // user_query: "你的自定义分析需求",  // 可选
  // api_key: "你的API密钥"  // 可选
};

fetch(url, {
  method: "POST",
  headers: {
    "Content-Type": "application/json"
  },
  body: JSON.stringify(data)
})
.then(response => response.json())
.then(result => {
  console.log("分析结果:", result);
})
.catch(error => {
  console.error("错误:", error);
});
```

## ⚙️ 配置说明

### 环境变量

在项目根目录的 `.env` 文件中配置：

```env
DASHSCOPE_API_KEY=your_api_key_here
```

### 依赖安装

如果需要安装依赖：

```bash
pandas-ai_env\Scripts\activate
pip install fastapi uvicorn
```

## 📊 默认分析模板

如果不提供 `user_query`，API 将使用默认的舆情分析模板，包含以下内容：

1. **执行摘要** - 总体态势、关键发现、风险等级
2. **舆情概览** - 数据统计、平台分布、地域热度
3. **情绪分析** - 正/中/负面比例、归因分析
4. **热点事件解析** - 代表性事件、传播路径
5. **用户行为与关键词洞察** - 高频词、语境分析
6. **风险预警与防控建议** - 风险等级、具体建议
7. **舆情健康度评分** - 10分制评分

## ❓ 常见问题

### 1. 文件不存在错误

确保 `excel_path` 参数中的文件路径正确，且文件存在于项目目录中。

### 2. API Key 错误

- 在请求中提供 `api_key` 参数，或
- 设置环境变量 `DASHSCOPE_API_KEY`

### 3. 分析超时

- 分析时间可能较长，建议设置客户端超时时间为 30 分钟或更长
- 可以使用异步调用方式，先提交任务，然后轮询结果

## 📝 日志文件

API 运行时会生成以下日志文件：

- `refine_prompt.json` - 保存提示词和响应
- `result.jsonl` - 保存分析结果

## 🎯 注意事项

1. 确保虚拟环境已激活
2. 确保环境变量或请求参数中有有效的 API Key
3. 分析过程可能需要较长时间，请耐心等待
4. 建议使用 Swagger UI (http://localhost:8000/docs) 进行交互式测试

## 📞 技术支持

如有问题，请检查：
1. API 服务器是否正常运行
2. 环境变量配置是否正确
3. Excel 文件路径是否有效
4. 网络连接是否正常