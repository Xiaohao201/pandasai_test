import requests
import json
from typing import List, Dict
import dashscope
import os

dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

def call_qwen(messages: List[Dict], model_name: str = "qwen-flash", temperature: float = 0.7, top_p: float = 0.9):
    headers = {
        "Authorization": f"Bearer {dashscope.api_key}",
        'X-DashScope-DataInspection': json.dumps({"input": "disable", "output": "disable"}),
        "Content-Type": "application/json"
    }
    data = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p
    }
    response = requests.post(
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        headers=headers,
        json=data
    )
    if response.status_code == 200:
        return response.json()
    else:
        print(f"API调用失败: {response.status_code}, {response.text}")
        return None

if __name__ == "__main__":
    messages = [{"role": "user", "content": "你好，我是小明，请用中文回答我一个问题。"}]
    response = call_qwen(messages)
    print(response)