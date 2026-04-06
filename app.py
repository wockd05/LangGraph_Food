from dotenv import load_dotenv
load_dotenv()

from graph import app, LunchState
import gradio as gr


# ============================================================
# 그래프 시각화 이미지 생성
# ============================================================

try:
    graph_image = app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(graph_image)
    has_graph_image = True
except Exception:
    has_graph_image = False


# ============================================================
# Gradio UI
# ============================================================

def chat(user_message, history):
    result = app.invoke({
        "messages": [],
        "user_input": user_message,
        "weather_info": "",
        "user_location": "",
        "user_x": "",
        "user_y": "",
        "target_location": "",
        "target_x": "",
        "target_y": "",
        "detected_categories": [],
        "search_keyword": "",
        "한식_places": "",
        "중식_places": "",
        "양식_places": "",
        "일식_places": "",
        "한식_rec": "",
        "중식_rec": "",
        "양식_rec": "",
        "일식_rec": "",
        "final_recommendation": "",
    })
    return result["final_recommendation"]


with gr.Blocks(title="🍜 날씨 기반 점메추 봇") as demo:
    gr.Markdown("# 🍜 날씨 기반 점메추 봇")
    gr.Markdown(
        "현재 날씨를 자동으로 확인하고, 한식·중식·양식·일식별로 점심 메뉴를 추천해드려요!\n\n"
        "**사용 모델**: 날씨 조회 `gpt-5-nano` → 메뉴 추천 `gemini-3.1-pro-preview` (4개 노드 병렬 실행)"
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.ChatInterface(
                fn=chat,
                examples=[
                    "점심 뭐 먹지?",
                    "매운거 땡기는데 혼밥으로 추천해줘",
                    "오늘 단체회식인데 4명이서 먹을만한 거",
                    "담백하고 건강한 메뉴 추천해줘",
                ],
                title="",
            )
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Agent 그래프 구조")
            if has_graph_image:
                gr.Image("graph.png", label="LangGraph 흐름")
            else:
                gr.Markdown("""
```
weather_agent (gpt-5-nano)
    → tools (get_weather)
    → save_weather
    ├→ 한식_recommender ─┐
    ├→ 중식_recommender  │→ merger
    ├→ 양식_recommender  │
    └→ 일식_recommender ─┘
```
                """)

demo.launch()
