import json
import os
import pandas as pd
from pandasai import SmartDataframe
from pandasai.llm.base import LLM
from pandasai.schemas.df_config import Config
import requests

from call_qwen import call_qwen

# ==============================
# 1. 自定义 Qwen LLM 类（兼容 pandasai）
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
                # # 后处理：移除pandasai不允许的导入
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
        # 先按行处理
        lines = code.split('\n')
        cleaned_lines = []

        for line in lines:
            stripped = line.strip()
            # 跳过包含 eval/exec 的行（或替换为安全替代）
            if 'eval(' in stripped or 'exec(' in stripped:
                # 可选择跳过整行，或替换为注释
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
5. 如果没有任何可执行项，返回：“无有效分析任务”。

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
            # plot 的 value 是文件路径，已经是 str
            return res
        else:
            return res
    else:
        return str(res)  # fallback


# ==============================
# 2. 主程序
# ==============================
def main():
    # --- 配置 ---
    API_KEY = os.getenv("DASHSCOPE_API_KEY")  # 建议用环境变量
    if not API_KEY:
        raise ValueError("请设置环境变量 DASHSCOPE_API_KEY")

    EXCEL_PATH = "1767668830264-[舆情数据导出]上海缙嘉-且初品牌-2026-01-06_09_58.xlsx"

    # --- 加载数据 ---
    df = pd.read_excel(EXCEL_PATH)
    print(f"成功加载数据，共 {len(df)} 行，{len(df.columns)} 列")

    # --- 初始化 LLM 和 SmartDataframe ---
    llm = QwenLLM(api_key=API_KEY)
    config = Config(
        llm=llm,
        verbose=True,
        enforce_privacy=True,
        enable_cache=False,
        save_logs=False,
        description="请用中文回答",
        # 👇 关键：添加 re 和 collections 到白名单
        custom_whitelisted_dependencies=["collections", "numpy", "matplotlib", "wordcloud", "re"] # jieba 在沙箱中执行不安全
    )
    smart_df = SmartDataframe(df, config=config)

    # --- 强约束提示词：要求直接输出自然语言报告 ---
    USER_REQUIREMENTS = """
你是一名资深舆情分析专家，擅长从海量社交媒体数据中提炼关键趋势、情绪动向与风险预警信号。现在，请基于所提供的“鱼你在一起”品牌近7天内的全网舆情监测数据，撰写一份结构完整、逻辑严谨、可视化表达强、具有决策参考价值的《“鱼你在一起”7天舆情分析报告及舆情防控建议》。

【报告目标】
1. 向潜在客户展示我方舆情监测系统的精准性、全面性和智能分析能力；
2. 呈现品牌当前的公众认知画像、传播热度、情绪分布与潜在风险；
3. 提供可落地的舆情引导与危机防控策略建议，体现专业服务价值；
4. 报告需具备高度可读性，适合非专业人士快速掌握核心信息。

【报告结构要求】
一、执行摘要（Executive Summary）
- 简明扼要概括本期舆情总体态势（如：整体平稳/局部波动/存在隐忧等）
- 关键发现3条（如新开店引发关注、偶发负面苗头、用户自发传播亮点等）
- 风险等级评定（蓝/黄/橙/红），并说明依据

二、舆情概览（Overview）
- 时间范围：最近7天（精确到日）
- 数据总量统计：总声量、平台分布（抖音、快手、视频号、微博、小红书等）
- 媒体层级构成：KOL/自媒体/普通网民占比
- 地域热度地图（Top 5城市及其讨论焦点）
- 舆情走势图（按天列出每日声量变化，识别高峰节点）

三、情绪分析（Sentiment Analysis）
- 正/中/负情绪比例饼图描述
- 中性内容特征解读（如：提及但无评价、生活场景自然露出）
- 正面内容归因（如新品推广、门店服务好评、促销活动反馈）
- 负面情绪聚焦点（如有投诉、差评、食品安全疑虑等需重点标注）

四、热点事件解析（Key Incidents）
- 列出2~3个最具代表性的舆情事件（如：新店开业、用户UGC传播、疑似负面反馈）
- 每个事件包括：
   - 事件概述
   - 传播路径简析（是否源发？是否有扩散？）
   - 情绪倾向与互动表现（点赞、评论、转发情况）
   - 潜在影响评估

五、用户行为与关键词洞察（User Behavior & Keywords）
- 高频关键词云图描述（提取前10关键词，突出“酸菜鱼”“新品”“到店体验”等）
- 用户典型语境分析（如：“天天吃”反映复购意愿，“宝子们”体现年轻化社群语言）
- 自发传播案例挖掘（如普通用户在年度回顾视频中自然提及，展现品牌渗透力）

六、风险预警与防控建议（Risk Alert & Recommendations）
- 当前风险等级判定及理由
- 存在的潜在隐患（如：个别差评未回应、区域热度不均、缺乏KOL背书等）
- 三条具体建议：
   1. 主动运营建议（如：联动地方达人探店）
   2. 危机预防机制（如：建立差评48小时响应流程）
   3. 正向引导策略（如：发起#我的鱼你在一起时刻 UGC活动）

七、结语：品牌舆情健康度评分（10分制）
- 综合打分，并附一句话总结：“鱼你在一起”目前处于何种发展阶段的舆情生态？

【风格要求】
- 语言专业但不失生动，避免技术术语堆砌
- 多用数据支撑观点，强调“我们监测到了什么 + 它意味着什么”
- 可适当使用比喻增强可读性（如：“品牌如一条游动的鱼，在年轻群体中悄然入席”）
- 输出格式为标准报告文档结构，段落分明，重点加粗或编号突出
"""


    refine_prompt = build_refine_prompt(USER_REQUIREMENTS, df.columns.tolist())

    messages = [
        {"role": "system", "content": """
            你是一个数据分析任务编排专家。生成出来的内容是为了符合pandasai的输入要求，不要包含任何其他内容。
            全文使用简体中文，请生成安全的 Python 代码，严格遵守以下规则：

            1. 只允许使用 pandas、numpy、matplotlib.pyplot、re、collections 等数据分析库；
            2. **绝对禁止使用以下任何函数或操作**：
            - eval(), exec(), open(), os.*, sys.*, importlib, __import__
            3. **所有变量必须来自原始 DataFrame 的列（列名：{columns}），或在代码中显式定义**；
            4. 如果需要提取关键词，请先从文本列（如 'content', 'text', 'comment' 等）中处理，**不能直接使用未定义的变量如 `keywords`**；
            5. 不要保存图片到文件（如 plt.savefig），只需返回图表对象；
            6. 所有操作必须在内存中完成。
            7. **必须将最终输出赋值给变量 `result`**，例如：
    - 如果是表格：`result = filtered_df`
    - 如果是文字总结：`result = "正面情绪占比 60%"`
    - 如果是图表：`result = plt` （pandasai 会自动处理）
    - 不要使用 print() 作为主要输出方式
            8. 确保 `result` 在所有代码路径下都有定义，不能为 None。

            违反上述规则将导致程序崩溃，请务必遵守！
""".format(columns=", ".join(df.columns.tolist()))
        },
        {"role": "user", "content": refine_prompt}
    ]

    response = call_qwen(messages)
    with open("refine_prompt.json", "a", encoding='utf-8') as f:
        f.write(json.dumps({'user': messages[1]['content'], 'system': messages[0]['content'], 'response': response}, ensure_ascii=False) + '\n')



    response = response["choices"][0]["message"]["content"]
    # --- 调用 SmartDataframe ---
    print("\n正在调用 Qwen 分析数据...\n")
    result = smart_df.chat(response)
    serializable_result = make_serializable(result)
    with open("result.jsonl", "a", encoding='utf-8') as f:
        f.write(json.dumps({
            'messages': response,
            'response': serializable_result
        }, ensure_ascii=False) + '\n')


    # --- 输出结果 ---
    print("生成的舆情分析摘要：")
    print("=" * 60)
    print(result)
    print("=" * 60)


if __name__ == "__main__":
    main()
