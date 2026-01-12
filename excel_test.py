import os
import json
import pandas as pd
import requests
from pandasai import SmartDataframe
from pandasai.llm.base import LLM
from typing import List, Dict, Any, Optional

# ======================
# 1. Qwen LLM 配置（保持不变）
# ======================

api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise EnvironmentError("请设置 DASHSCOPE_API_KEY 环境变量")


class QwenLLM(LLM):
    @property
    def type(self) -> str:
        return "qwen-plus"

    def call(self, prompt: str, **kwargs) -> str:
        if hasattr(prompt, "to_string"):
            prompt = prompt.to_string()
        elif not isinstance(prompt, str):
            prompt = str(prompt)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "qwen-plus",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 0.9
        }
        resp = requests.post(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=3000
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            raise RuntimeError(f"Qwen API 错误: {resp.status_code} - {resp.text}")


# ======================
# 2. 工具函数（保持不变）
# ======================

def load_main_sheet(path: str) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    dfs = {}
    for name, df in sheets.items():
        df = df.dropna(how='all').reset_index(drop=True)
        if df.empty:
            continue
        first_row = df.iloc[0]
        valid = [x for x in first_row if pd.notna(x)]
        if valid and sum(isinstance(x, str) for x in valid) / len(valid) > 0.7 and len(df) > 1:
            df.columns = df.iloc[0].astype(str).str.strip()
            df = df.iloc[1:].reset_index(drop=True)
        else:
            df.columns = [f"col_{i}" for i in range(df.shape[1])]
        df = df.dropna(axis=1, how='all')
        if not df.empty:
            dfs[name] = df
    if not dfs:
        raise ValueError("无有效数据")
    return max(dfs.values(), key=len)


def sanitize_for_pandasai(df: pd.DataFrame) -> pd.DataFrame:
    """
    仅对数据做“展示层”清洗，不影响计算能力。
    - 清理列名（合法化）
    - 清理单元格中的控制字符（\n\t\r）
    - 不改变数据类型！
    """
    # 1. 清理列名
    clean_cols = []
    for i, col in enumerate(df.columns):
        col_str = str(col).strip()
        if not col_str or col_str.lower() in ('unnamed: ' + str(i), 'nan', 'none'):
            clean_cols.append(f"col_{i}")
        else:
            clean_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in col_str)
            clean_name = clean_name.strip().replace(" ", "_")
            clean_cols.append(clean_name or f"col_{i}")
    df = df.copy()
    df.columns = clean_cols

    # 2. 对 object 类型列（通常是字符串）清理控制字符
    for col in df.columns:
        if df[col].dtype == 'object':
            # 只对 object 列操作，避免影响 int/float/datetime
            df[col] = df[col].astype(str).replace("nan", "")  # 先转字符串处理
            df[col] = df[col].str.replace(r'[\r\n\t]', ' ', regex=True).str.strip()
            # 注意：这里虽然转了 str，但原本就是 object（文本），所以无损
    
    return df


# ======================
# 3. 新增：意图判断 & 报告处理逻辑
# ======================

INTENT_CLASSIFICATION_PROMPT = """
请判断以下用户请求的主要意图属于哪一类：

- A: 对表格数据进行直接分析（例如查询、计算、筛选、排序、统计等，期望得到一个简短答案或结果）
- B: 生成一份结构化的报告或文档（例如“写一份月报”、“生成包含分析的总结”、“输出带解释的报告”等）

仅回答 A 或 B。

用户请求："{user_input}"
"""

DECOMPOSE_PROMPT = """
请将以下报告需求拆分为多个独立、具体的子任务，每个子任务应聚焦于一个可执行的数据查询或计算。
不要包含主观评价、预测、外部知识或无法从数据表中直接得出的内容。

以纯 JSON 列表格式返回，不要任何额外文字。

示例输入："在报告中加入销售额Top3的产品和各地区平均利润"
示例输出：["销售额Top3的产品", "各地区平均利润"]

用户请求："{user_input}"
"""

FEASIBILITY_PROMPT = """
你是一名数据工程师。给你一张数据表的**完整列名**和**少量示例行**（仅用于理解字段含义，不代表全表内容）。

列名和示例如下：
{table_summary}

现在，请判断：对于以下问题，**是否可以通过编写确定性代码（如 pandas 筛选、分组、计数等）从整张表中得到答案？**

判断标准：
✅ YES 的条件：
- 所需信息对应的列存在于列名中（例如问“2024年记录数”，而有“发布时间”列）
- 操作是客观、确定性的（如按年过滤、计数、Top N 等）
- 即使结果可能为 0，只要操作合法就算可行

❌ NO 的条件：
- 问题涉及表中不存在的字段（如“情绪”、“满意度”）
- 需要主观判断、解释原因、预测未来、使用外部知识
- 问题模糊不清，无法转化为代码操作

问题："{sub_task}"

请仅回答：YES 或 NO
"""


def classify_intent(user_input: str, llm) -> str:
    prompt = INTENT_CLASSIFICATION_PROMPT.format(user_input=user_input)
    response = llm.call(prompt).strip()
    # 将提示词的输入和输出都追加写入到classify_intent.jsonl文件中
    with open("classify_intent.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")
    return "A" if "A" in response else "B"


def decompose_report_request(user_input: str, llm) -> List[str]:
    prompt = DECOMPOSE_PROMPT.format(user_input=user_input)
    try:
        raw = llm.call(prompt).strip()
        tasks = json.loads(raw)
        return [t.strip() for t in tasks if isinstance(t, str) and t.strip()]
    except Exception as e:
        print(f"[Warning] Decompose failed: {e}. Fallback to single task.")
        return [user_input]


def _summarize_dataframe_for_llm(df: pd.DataFrame, n_rows: int = 2, max_col_width: int = 30) -> str:
    if df.empty:
        return "表格为空。"
    
    cols = ", ".join(str(c) for c in df.columns)
    sample_df = df.head(n_rows).copy()
    for col in sample_df.columns:
        sample_df[col] = sample_df[col].astype(str).str[:max_col_width]
    
    sample_lines = []
    for _, row in sample_df.iterrows():
        sample_lines.append("  " + " | ".join(str(v) for v in row))
    
    return (
        f"列名：{cols}\n"
        f"（以下为前 {len(sample_df)} 行示例，仅用于理解字段含义，不代表全表内容）\n"
        + "\n".join(sample_lines)
    ).strip()


def is_feasible(sub_task: str, df: pd.DataFrame, llm) -> bool:
    """
    判断子任务是否可由当前表格回答，使用表头+前几行数据作为上下文
    """
    table_summary = _summarize_dataframe_for_llm(df, n_rows=3, max_col_width=40)
    
    prompt = f"""
你面前有一张数据表，其前几行数据如下（已截断长文本）：

{table_summary}

请严格判断以下问题是否能**仅通过这张表中的现有数据**直接回答（不允许预测、推测、主观解释、外部知识或虚构内容）：

问题："{sub_task}"

如果可以，请回答：YES  
如果不行（包括缺少字段、需要未来预测、需要解释原因、涉及表中不存在的概念等），请回答：NO
""".strip()

    response = llm.call(prompt).strip().upper()
    # 将提示词的输入和输出都追加写入到is_feasible.jsonl文件中
    with open("is_feasible.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")
    return response == "YES"


def execute_feasible_tasks(sdf: SmartDataframe, feasible_tasks: List[str]) -> Dict[str, str]:
    results = {}
    for task in feasible_tasks:
        try:
            res = sdf.chat(task)
            if hasattr(res, 'to_string'):
                res = res.to_string()
            elif isinstance(res, (pd.DataFrame, pd.Series)):
                res = str(res)
            results[task] = str(res)
        except Exception as e:
            results[task] = f"[分析失败: {str(e)}]"
    return results


def reconstruct_prompt(original: str, feasible_tasks: List[str]) -> str:
    if not feasible_tasks:
        return "基于可用数据生成报告。"
    new_req = "、".join(feasible_tasks)
    return f"请生成一份报告，包含以下内容：{new_req}。"


# ======================
# 4. 主函数：智能路由入口
# ======================

def excel_smart_handler(file_path: str, user_query: str) -> Dict[str, Any]:
    # 加载并清洗数据
    df = load_main_sheet(file_path)
    df = df.dropna(axis=1, how='all')
    df.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(df.columns)]
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S').fillna("")
        else:
            df[col] = df[col].astype(str).replace("nan", "")
    df = sanitize_for_pandasai(df)

    llm = QwenLLM()
    sdf = SmartDataframe(
        df,
        config={
            "llm": llm,
            "description": "请用中文回答",
            "enable_cache": False
        }
    )

    # 第一阶段：判断意图
    intent = classify_intent(user_query, llm)

    if intent == "A":
        # 直接分析
        try:
            result = sdf.chat(user_query)
            return {"type": "analysis", "result": str(result)}
        except Exception as e:
            return {"type": "analysis", "error": str(e)}

    else:  # intent == "B"
        # 报告模式：拆解 + 过滤 + 执行
        sub_tasks = decompose_report_request(user_query, llm)
        feasible_tasks = [
            task for task in sub_tasks
            if is_feasible(task, df, llm)
        ]
        data_fragments = execute_feasible_tasks(sdf, feasible_tasks)
        final_prompt = reconstruct_prompt(user_query, feasible_tasks)

        return {
            "type": "report",
            "original_query": user_query,
            "final_prompt": final_prompt,
            "data_fragments": data_fragments,
            "feasible_tasks": feasible_tasks,
            "ignored_tasks": [t for t in sub_tasks if t not in feasible_tasks]
        }


# ======================
# 5. 兼容旧接口（可选）
# ======================

def excel_qa(file_path: str, query: str) -> str:
    """旧接口，仅用于纯分析场景（兼容）"""
    result = excel_smart_handler(file_path, query)
    if result["type"] == "analysis":
        return result.get("result", result.get("error", "分析失败"))
    else:
        # 如果被误判为报告，也返回最终提示+数据作为 fallback
        fragments = "\n".join(f"- {k}: {v}" for k, v in result["data_fragments"].items())
        return f"【修正后需求】{result['final_prompt']}\n\n【提取的数据】\n{fragments}"


# ======================
# 6. 测试入口
# ======================

if __name__ == "__main__":
    file_path = "1767511302141-瑶雪-光明区2024-2025年舆情台账_- 量化用.xlsx"
    
    # 示例1：纯分析
    # query = "总共有多少条记录？"

    # 示例2：生成报告（含部分不可行需求）
    query = """
    请生成一份舆情分析报告，包含：
    1. 总记录数
    2. “主题类别”的 Top 5
    3. 2024 vs 2025 同比增减幅   """

    output = excel_smart_handler(file_path, query)

    if output["type"] == "analysis":
        print("【分析结果】")
        print(output["result"])
    else:
        print("【报告模式】")
        print("原始需求:", output["original_query"])
        print("修正后需求:", output["final_prompt"])
        print("忽略的需求:", output["ignored_tasks"])
        print("\n【数据片段】")
        for task, res in output["data_fragments"].items():
            print(f"- {task}:\n{res}\n")

    # 保存结果（可选）
    with open("smart_result.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)