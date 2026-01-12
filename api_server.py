import json
import os
import pandas as pd
from pandasai import SmartDataframe
from pandasai.llm.base import LLM
from pandasai.schemas.df_config import Config
import requests
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from call_qwen import call_qwen

app = FastAPI(title="舆情分析 API", description="基于 PandasAI 和 Qwen 的舆情数据分析 API")


# ==============================
# 数据模型
# ==============================
class AnalysisRequest(BaseModel):
    excel_path: str
    user_query: Optional[str] = None
    api_key: Optional[str] = None


# ==============================
# 自定义 Qwen LLM 类（兼容 pandasai）
# ==============================
class QwenLLM(LLM):
    def __init__(self, api_key: str):
        self.api_key = api_key

    @property
    def type(self) -> str:
        return "qwen3-coder-plus"

    def call(self, instruction, context=None) -> str:
        # 确保 instruction 是字符串
        if hasattr(instruction, "to_string"):
            prompt = instruction.to_string()
        elif not isinstance(instruction, str):
            prompt = str(instruction)
        else:
            prompt = instruction

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            'X-DashScope-DataInspection': json.dumps({"input": "disable", "output": "disable"}),
            "Content-Type": "application/json"
        }
        data = {
            "model": "qwen3-coder-plus",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_p": 0.9
        }
        try:
            resp = requests.post(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=3000  # 30分钟超时
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"].strip()
                # 后处理：移除pandasai不允许的导入
                content = self._post_process_code(content)
                return content
            else:
                error_msg = f"Qwen API 错误: {resp.status_code} - {resp.text}"
                print(error_msg)
                return "无法生成分析结果，请检查数据或网络。"
        except Exception as e:
            return f"请求异常: {str(e)}"

    def _post_process_code(self, code: str) -> str:
        """移除或替换不安全/不允许的代码"""
        lines = code.split('\n')
        cleaned_lines = []

        for line in lines:
            stripped = line.strip()
            # 跳过包含 eval/exec 的行
            if 'eval(' in stripped or 'exec(' in stripped:
                cleaned_lines.append("# UNSAFE CODE REMOVED: " + line)
            else:
                cleaned_lines.append(line)

        code = '\n'.join(cleaned_lines)

        # 进一步全局替换（防御性）
        code = code.replace('eval(', '# eval disabled: ')
        code = code.replace('exec(', '# exec disabled: ')

        return code


def build_refine_prompt(user_query: str, columns: list) -> str:
    cols_str = ", ".join(columns)
    return f"""
你是一个数据分析任务编排专家。请根据用户的分析需求和表格的实际字段，生成一个**精确、可执行、无歧义的内部指令**，用于交给 pandas 智能代理执行。

【用户原始需求】
{user_query.strip()}

【表格实际字段】
{cols_str}

【生成规则】
1. 仅保留用户需求中**字段存在且逻辑可执行**的部分；
2. 将模糊表述转为字段中存在的字段；
3. 输出格式：用中文分号分隔的清晰任务列表，每项以动词开头；
4. **不要解释、不要说明删减原因、不要 markdown**；
5. 如果没有任何可执行项，返回："无有效分析任务"。

请生成内部执行指令：
"""


def make_serializable(res):
    if isinstance(res, dict):
        if res.get("type") == "dataframe" and hasattr(res["value"], "to_dict"):
            return {
                "type": "dataframe",
                "value": res["value"].to_dict(orient="records")
            }
        elif res.get("type") == "plot":
            return res
        else:
            return res
    else:
        return str(res)


def generate_analysis(excel_path: str, user_query: str, api_key: str):
    """执行舆情分析的核心逻辑"""
    
    # --- 加载数据 ---
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"读取 Excel 文件失败: {str(e)}")
    
    print(f"成功加载数据，共 {len(df)} 行，{len(df.columns)} 列")

    # --- 初始化 LLM 和 SmartDataframe ---
    llm = QwenLLM(api_key=api_key)
    config = Config(
        llm=llm,
        verbose=True,
        enforce_privacy=True,
        enable_cache=False,
        save_logs=False,
        description="请用中文回答",
        custom_whitelisted_dependencies=["collections", "numpy", "matplotlib", "wordcloud", "re"]
    )
    smart_df = SmartDataframe(df, config=config)

    # 如果没有提供用户需求，使用默认的舆情分析需求
    if not user_query or user_query.strip() == "":
        USER_REQUIREMENTS = """
你是一名资深舆情分析专家，擅长从海量社交媒体数据中提炼关键趋势、情绪动向与风险预警信号。现在，请基于所提供的"鱼你在一起"品牌近7天内的全网舆情监测数据，撰写一份结构完整、逻辑严谨、可视化表达强、具有决策参考价值的《"鱼你在一起"7天舆情分析报告及舆情防控建议》。

【报告目标】
1. 向潜在客户展示我方舆情监测系统的精准性、全面性和智能分析能力；
2. 呈现品牌当前的公众认知画像、传播热度、情绪分布与潜在风险；
3. 提供可落地的舆情引导与危机防控策略建议，体现专业服务价值；
4. 报告需具备高度可读性，适合非专业人士快速掌握核心信息。

【报告结构要求】
一、执行摘要
- 简明扼要概括本期舆情总体态势
- 关键发现3条
- 风险等级评定（蓝/黄/橙/红），并说明依据

二、舆情概览
- 时间范围：最近7天
- 数据总量统计：总声量、平台分布
- 媒体层级构成
- 地域热度地图（Top 5城市）
- 舆情走势图（按天列出每日声量变化）

三、情绪分析
- 正/中/负情绪比例饼图描述
- 正面内容归因
- 负面情绪聚焦点

四、热点事件解析
- 列出2~3个最具代表性的舆情事件
- 每个事件包括概述、传播路径、情绪倾向、潜在影响评估

五、用户行为与关键词洞察
- 高频关键词云图描述（前10关键词）
- 用户典型语境分析

六、风险预警与防控建议
- 当前风险等级判定及理由
- 三条具体建议

七、结语：品牌舆情健康度评分（10分制）
"""
    else:
        USER_REQUIREMENTS = user_query

    refine_prompt = build_refine_prompt(USER_REQUIREMENTS, df.columns.tolist())

    messages = [
        {"role": "system", "content": f"""
            你是一个数据分析任务编排专家。生成出来的内容是为了符合pandasai的输入要求，不要包含任何其他内容。
            全文使用简体中文，请生成安全的 Python 代码，严格遵守以下规则：

            1. 只允许使用 pandas、numpy、matplotlib.pyplot、re、collections 等数据分析库；
            2. **绝对禁止使用以下任何函数或操作**：
            - eval(), exec(), open(), os.*, sys.*, importlib, __import__
            3. **所有变量必须来自原始 DataFrame 的列（列名：{', '.join(df.columns.tolist())}），或在代码中显式定义**；
            4. 如果需要提取关键词，请先从文本列（如 'content', 'text', 'comment' 等）中处理；
            5. 不要保存图片到文件，只需返回图表对象；
            6. 所有操作必须在内存中完成。
            7. **必须将最终输出赋值给变量 `result`**；
            8. 确保 `result` 在所有代码路径下都有定义，不能为 None。

            违反上述规则将导致程序崩溃，请务必遵守！
"""},
        {"role": "user", "content": refine_prompt}
    ]

    # 调用 Qwen 生成执行指令
    response = call_qwen(messages)
    
    # 保存日志
    with open("refine_prompt.json", "a", encoding='utf-8') as f:
        f.write(json.dumps({'user': messages[1]['content'], 'system': messages[0]['content'], 'response': response}, ensure_ascii=False) + '\n')

    if isinstance(response, dict) and "choices" in response:
        response = response["choices"][0]["message"]["content"]
    else:
        raise HTTPException(status_code=500, detail="Qwen API 返回格式异常")

    # --- 调用 SmartDataframe ---
    print("\n正在调用 Qwen 分析数据...\n")
    result = smart_df.chat(response)
    serializable_result = make_serializable(result)
    
    # 保存结果日志
    with open("result.jsonl", "a", encoding='utf-8') as f:
        f.write(json.dumps({
            'messages': response,
            'response': serializable_result
        }, ensure_ascii=False) + '\n')

    return {
        "success": True,
        "data": serializable_result,
        "query": response
    }


# ==============================
# API 路由
# ==============================

@app.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "舆情分析 API",
        "version": "1.0.0",
        "endpoints": {
            "/analyze": "POST - 执行舆情分析",
            "/health": "GET - 健康检查"
        }
    }


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {"status": "healthy", "service": "sentiment-analysis-api"}


@app.post("/analyze")
async def analyze_sentiment(request: AnalysisRequest):
    """
    执行舆情分析
    
    参数:
    - excel_path: Excel 文件路径
    - user_query: 用户查询需求（可选，如果不提供则使用默认的舆情分析模板）
    - api_key: Qwen API 密钥（可选，如果不提供则使用环境变量）
    
    返回:
    - 分析结果 JSON
    """
    # 获取 API Key
    if request.api_key:
        api_key = request.api_key
    else:
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise HTTPException(status_code=400, detail="请提供 api_key 或设置环境变量 DASHSCOPE_API_KEY")
    
    # 检查文件是否存在
    if not os.path.exists(request.excel_path):
        raise HTTPException(status_code=404, detail=f"文件不存在: {request.excel_path}")
    
    try:
        # 执行分析
        result = generate_analysis(
            excel_path=request.excel_path,
            user_query=request.user_query or "",
            api_key=api_key
        )
        return result
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"分析过程中发生错误: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004)