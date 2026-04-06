import os
import json
import re
import math
from typing import TypedDict, Annotated

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
import requests


# ============================================================
# State 정의
# ============================================================

class LunchState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_input: str
    weather_info: str
    user_location: str     # 현재 위치 (출발지, 거리 계산 기준)
    user_x: str
    user_y: str
    target_location: str   # 목적지 (검색할 동네, 없으면 현재 위치와 동일)
    target_x: str
    target_y: str
    detected_categories: list
    search_keyword: str
    한식_places: str
    중식_places: str
    양식_places: str
    일식_places: str
    한식_rec: str
    중식_rec: str
    양식_rec: str
    일식_rec: str
    final_recommendation: str


ALL_CATEGORIES = ["한식", "중식", "양식", "일식"]


# ============================================================
# 유틸 함수
# ============================================================

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """두 좌표 간 직선 거리(미터)를 반환합니다. (Haversine 공식)"""
    R = 6_371_000  # 지구 반지름(m)
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ============================================================
# 카카오 API 유틸
# ============================================================

def kakao_search(query: str, x: str = "", y: str = "", radius: int = 0, size: int = 5, category_group_code: str = "") -> list:
    """카카오 로컬 키워드 검색."""
    API_KEY = os.getenv("KAKAO_API_KEY")
    headers = {"Authorization": f"KakaoAK {API_KEY}"}
    params = {"query": query, "size": size}
    if category_group_code:
        params["category_group_code"] = category_group_code
    if x and y:
        params["x"] = x
        params["y"] = y
        params["sort"] = "distance"
    if radius:
        params["radius"] = radius

    try:
        response = requests.get(
            "https://dapi.kakao.com/v2/local/search/keyword.json",
            headers=headers, params=params, timeout=5
        )
        return response.json().get("documents", [])
    except Exception:
        return []


def format_places(documents: list, user_x: str = "", user_y: str = "") -> str:
    """검색 결과를 문자열로 포맷팅. user_x/user_y가 있으면 Haversine 거리 계산."""
    if not documents:
        return "검색 결과 없음"

    has_user_loc = bool(user_x and user_y)

    results = []
    for place in documents:
        # 사용자 현재 위치 → 음식점 직선 거리 계산
        if has_user_loc:
            try:
                # 카카오 좌표는 x=경도(lon), y=위도(lat)
                distance_m = round(haversine_distance(
                    float(user_y), float(user_x),
                    float(place["y"]), float(place["x"])
                ))
            except Exception:
                distance_m = 0
        else:
            distance_m = 0

        if distance_m > 0:
            if distance_m < 1000:
                walk_min = round(distance_m / 67)
                dist_str = f"{distance_m}m (도보 약 {walk_min}분)"
            else:
                dist_km = distance_m / 1000
                # 500 m/min ≈ 30 km/h (도심 실주행 기준)
                car_min = round(distance_m / 500)
                dist_str = f"{dist_km:.1f}km (차량 약 {car_min}분)"
        else:
            dist_str = ""

        subcategory = place["category_name"].split(" > ")[-1]
        line = (
            f"- {place['place_name']} | {place['road_address_name'] or place['address_name']} "
            f"| {subcategory}"
        )
        if dist_str:
            line += f" | {dist_str}"
        line += f" | {place['phone'] or '전화번호 없음'}"
        results.append(line)
    return "\n".join(results)


# ============================================================
# Tool 정의
# ============================================================

@tool
def get_weather(city: str = "Gwangju") -> str:
    """현재 날씨 정보를 가져옵니다. 점심 메뉴 추천 전에 반드시 호출하세요.

    Args:
        city: 도시명 (기본값: Gwangju)

    Returns:
        현재 기온, 날씨 상태, 습도, 체감온도 정보
    """
    API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric&lang=kr"

    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        description = data["weather"][0]["description"]

        return (
            f"도시: {city}\n"
            f"기온: {temp}°C (체감 {feels_like}°C)\n"
            f"날씨: {description}\n"
            f"습도: {humidity}%"
        )
    except Exception as e:
        return f"날씨 조회 실패: {e}. 기본 조건으로 추천합니다."


# ============================================================
# LLM 인스턴스 생성
# ============================================================

def get_llm(provider: str, model: str, temperature: float = 0.7):
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature)
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)
    elif provider == "upstage":
        from langchain_upstage import ChatUpstage
        return ChatUpstage(model=model, temperature=temperature)
    else:
        raise ValueError(f"Unknown provider: {provider}")


weather_llm = get_llm("openai", "gpt-5-nano", temperature=0.0)
weather_llm_with_tools = weather_llm.bind_tools([get_weather])

nano_llm = get_llm("openai", "gpt-4o-mini", temperature=0.0)

recommend_llm = get_llm("google", "gemini-3.1-pro-preview", temperature=0.7)
# recommend_llm = get_llm("upstage", "solar-pro", temperature=0.7)


# ============================================================
# 시스템 프롬프트
# ============================================================

WEATHER_SYSTEM = """당신은 날씨 조회 담당입니다.
사용자가 메뉴 추천을 요청하면, 반드시 get_weather 도구를 호출하여 현재 날씨를 확인하세요.
도시는 기본값(Gwangju)을 사용하세요.
도구 호출 외에 다른 말은 하지 마세요."""

PARSE_SYSTEM = """사용자 메시지와 날씨 정보를 분석하여 아래 JSON 형식으로만 답하세요.

categories: 추천할 음식 종류 목록 (한식/중식/양식/일식 중 선택)
  규칙:
  1. 사용자가 특정 카테고리를 언급한 경우 → 해당 카테고리만
     - "짜장면","마라탕","짬뽕" → ["중식"]
     - "스시","라멘","돈카츠" → ["일식"]
     - "파스타","피자","스테이크" → ["양식"]
     - "국밥","삼겹살","비빔밥" → ["한식"]
  2. 사용자가 날씨/계절 기반 추천을 요청하거나 카테고리를 전혀 언급하지 않았는데 날씨 정보가 있는 경우
     → 날씨에 가장 잘 어울리는 카테고리 최대 2개만 선택
     한국의 날씨-음식 문화 감성을 반영할 것:
     - 비 오는 날: 막걸리에 파전, 칼국수, 감자탕 생각나는 날 → 한식 (+ 중식 짬뽕 가능)
     - 흐리고 습한 날: 따끈한 국물이 당기는 날 → 한식/중식
     - 추운 날(10°C↓): 뜨끈한 국밥, 순대국, 우동 → 한식/일식
     - 더운 날(28°C↑): 냉면, 콩국수, 냉우동, 냉라멘 → 한식/일식
     - 선선하고 맑은 날(18~24°C): 야외 느낌, 가볍게 → 양식/일식
     - 봄/가을 화창한 날: 나들이 기분, 뭐든 맛있는 날 → 양식/한식
  3. 카테고리 언급도 없고 날씨 정보도 없으면 → ["한식","중식","양식","일식"]

keyword: 카카오맵 검색에 쓸 구체적인 검색어 (사용자가 원하는 음식을 최대한 반영)
current_location: 사용자 현재 위치명 (없으면 "광주") — 거리 계산 기준점
target_location: 맛집을 찾을 목적지 동네 (없으면 current_location과 동일하게)
  - "수완동 맛집 찾아줘" → target_location: "광주 수완동"
  - "충장로 근처야" → target_location: "광주 충장로"
  - 목적지가 따로 없으면 current_location과 동일하게 설정

예시:
입력: "지금 무등산에 있어, 수완동 돈카츠 맛집 찾아줘" / 날씨: 18°C 맑음
출력: {"categories": ["일식"], "keyword": "돈카츠", "current_location": "광주 무등산", "target_location": "광주 수완동"}

입력: "오늘 날씨에 어울리는 점심 추천해줘" / 날씨: 기온 32°C, 날씨: 맑음, 습도 80%
출력: {"categories": ["한식","일식"], "keyword": "맛집", "current_location": "광주", "target_location": "광주"}

입력: "점심 뭐 먹지?" / 날씨: 기온 5°C, 날씨: 비
출력: {"categories": ["한식","중식"], "keyword": "맛집", "current_location": "광주", "target_location": "광주"}

입력: "혼밥으로 라멘 먹고 싶어" / 날씨: 없음
출력: {"categories": ["일식"], "keyword": "라멘", "current_location": "광주", "target_location": "광주"}"""

INTRO_SYSTEM = """사용자의 점심 추천 요청에 대해 친근하게 2~3문장으로 대화하듯 답합니다.

규칙:
- 현재 날씨와 사용자 요청을 언급하며 자연스럽게 시작
- 왜 이 카테고리를 추천하는지 날씨/감성 이유 한 줄
- 반말/친근체 사용 (예: "~죠", "~네요", "~어요")
- 비 오는 날이면 "비 오는 날엔 역시~" 같은 감성 멘트
- 추천 목록은 아래에 있으니 여기선 음식점 이름 언급 금지
- 이모지 1~2개 자연스럽게 포함
- 절대 "안녕하세요", "저는" 같은 자기소개 금지"""

CATEGORY_RECOMMEND_SYSTEM = """카카오맵에서 검색된 실제 광주 {category} 음식점 목록을 바탕으로 추천합니다.

## 날씨-음식 감성 추천 규칙
한국인의 날씨-음식 감성을 살려서 추천할 것:
- 비 오는 날: "비 오는 날엔 역시 OO죠" 같은 감성. 파전, 칼국수, 짬뽕, 감자탕처럼 비와 잘 어울리는 메뉴 강조
- 흐리고 습한 날: 따끈하고 속 든든한 국물 메뉴
- 추운 날(10°C↓): 뜨끈한 국밥, 찌개류, 우동. "몸이 절로 녹는" 느낌
- 더운 날(28°C↑): 냉면, 콩국수, 냉우동처럼 시원한 메뉴. "이 날씨엔 역시 시원한 OO"
- 선선하고 맑은 날: 가볍고 기분 좋게. "날씨 좋은 날엔 OO 한 접시"
- 매운맛 요청 시: 매운 메뉴 중심
- 혼밥: 1인 가능한 메뉴/음식점
- 단체: 함께 나눠 먹기 좋은 메뉴

## 반드시 지킬 규칙
- 자기소개, 인사말 없이 바로 추천 목록부터 시작
- 검색된 음식점 목록에 있는 곳만 추천
- 거리/이동시간 정보가 있으면 언급, 없으면 그냥 생략 (없다는 말도 하지 말 것)
- 위치를 모른다거나 거리 정보가 없다는 안내/사과 멘트 절대 금지

## 출력 형식
### 🍽️ {category}

1. **음식점명** - 주소 | 이동시간(있을 때만) | 추천 이유
2. **음식점명** - 주소 | 이동시간(있을 때만) | 추천 이유
3. **음식점명** - 주소 | 이동시간(있을 때만) | 추천 이유
"""


# ============================================================
# 노드 정의
# ============================================================

def extract_user_input(state: LunchState) -> str:
    """사용자 입력을 추출합니다.
    Studio: messages의 마지막 HumanMessage가 최신 입력 (user_input에 이전 값이 남아있을 수 있음)
    Gradio: messages가 비어있으므로 user_input 필드 사용"""
    # messages에 HumanMessage가 있으면 그게 최신 입력 (Studio 우선)
    for msg in reversed(state.get("messages", [])):
        if hasattr(msg, "type") and msg.type == "human":
            return msg.content
    # messages 없으면 user_input 필드 사용 (Gradio)
    return state.get("user_input", "") or "메뉴 추천해줘"


def weather_agent_node(state: LunchState) -> dict:
    user_input = extract_user_input(state)
    messages = [
        SystemMessage(content=WEATHER_SYSTEM),
        HumanMessage(content=user_input)
    ]
    response = weather_llm_with_tools.invoke(messages)
    return {"messages": [response], "user_input": user_input}


tool_node = ToolNode([get_weather])


def save_weather_node(state: LunchState) -> dict:
    for msg in reversed(state["messages"]):
        if hasattr(msg, "type") and msg.type == "tool":
            return {"weather_info": msg.content}
    return {"weather_info": "날씨 정보 없음"}


def geocode(location_name: str) -> tuple[str, str]:
    """지명을 카카오 API로 좌표(x, y)로 변환합니다."""
    if not location_name or location_name == "광주":
        return "", ""
    docs = kakao_search(query=location_name, size=1)
    if docs:
        return docs[0]["x"], docs[0]["y"]
    return "", ""


def parse_input_node(state: LunchState) -> dict:
    """카테고리, 검색 키워드, 현재위치, 목적지를 한 번에 파싱합니다."""
    user_input = state.get("user_input", "")
    weather_info = state.get("weather_info", "")

    human_content = f"사용자 메시지: {user_input}"
    if weather_info and weather_info != "날씨 정보 없음":
        human_content += f"\n날씨 정보: {weather_info}"

    response = nano_llm.invoke([
        SystemMessage(content=PARSE_SYSTEM),
        HumanMessage(content=human_content)
    ])

    try:
        text = response.content.strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        data = json.loads(match.group()) if match else {}
    except Exception:
        data = {}

    categories = data.get("categories", ALL_CATEGORIES)
    keyword = data.get("keyword", "맛집")
    current_loc = data.get("current_location", "광주")
    target_loc = data.get("target_location", current_loc)

    # 현재 위치 좌표 (거리 계산 기준)
    user_x, user_y = geocode(current_loc)

    # 목적지 좌표 (음식점 검색 기준) — 현재 위치와 다를 때만 별도 조회
    if target_loc == current_loc:
        target_x, target_y = user_x, user_y
    else:
        target_x, target_y = geocode(target_loc)

    return {
        "detected_categories": categories,
        "search_keyword": keyword,
        "user_location": current_loc,
        "user_x": user_x,
        "user_y": user_y,
        "target_location": target_loc,
        "target_x": target_x,
        "target_y": target_y,
    }


GENERIC_KEYWORDS = {"맛집", "음식점", "음식", "점심", "저녁", "메뉴", "추천", "뭐먹지", "뭐먹을까"}


def build_search_query(cat: str, keyword: str, single_category: bool) -> str:
    """카테고리와 키워드를 조합해 카카오 검색 쿼리를 만듭니다."""
    kw_lower = keyword.lower().replace(" ", "")
    is_generic = any(gk in kw_lower for gk in GENERIC_KEYWORDS)

    if single_category:
        # 단일 카테고리: 키워드 그대로 사용 (e.g. "광주 파스타", "광주 매운 짜장면")
        return f"광주 {keyword}" if not is_generic else f"광주 {cat}"
    else:
        # 복수 카테고리: 카테고리별로 다른 검색 (e.g. "광주 한식 매운", "광주 중식 매운")
        return f"광주 {cat} {keyword}" if not is_generic else f"광주 {cat}"


def search_restaurants_node(state: LunchState) -> dict:
    """카카오 API로 감지된 카테고리만 검색합니다.
    - 검색 중심 좌표: target_x/target_y (목적지)
    - 거리 표시 기준: user_x/user_y (현재 위치)
    """
    # 검색 기준 좌표: 목적지 우선, 없으면 현재 위치
    tx = state.get("target_x", "") or state.get("user_x", "")
    ty = state.get("target_y", "") or state.get("user_y", "")
    has_target = bool(tx and ty)

    # 거리 계산 기준: 현재 위치
    ux = state.get("user_x", "")
    uy = state.get("user_y", "")

    categories = state.get("detected_categories") or ALL_CATEGORIES
    keyword = state.get("search_keyword", "맛집")
    single = len(categories) == 1

    result = {f"{cat}_places": "" for cat in ALL_CATEGORIES}

    for cat in categories:
        query = build_search_query(cat, keyword, single)
        docs = kakao_search(
            query=query,
            x=tx, y=ty,
            radius=3000 if has_target else 0,
            size=5,
            category_group_code="FD6",
        )
        # 결과 없으면 카테고리명만으로 재검색
        if not docs:
            docs = kakao_search(
                query=f"광주 {cat}",
                x=tx, y=ty,
                radius=3000 if has_target else 0,
                size=5,
                category_group_code="FD6",
            )
        # 거리는 현재 위치 기준으로 Haversine 계산
        result[f"{cat}_places"] = format_places(docs, user_x=ux, user_y=uy)

    return result


def make_category_node(category: str):
    def category_node(state: LunchState) -> dict:
        # 감지된 카테고리가 아니면 스킵 (Send 라우팅 실패 시 안전장치)
        detected = state.get("detected_categories") or ALL_CATEGORIES
        if category not in detected:
            return {f"{category}_rec": ""}

        places = state.get(f"{category}_places", "검색 결과 없음")
        target_loc = state.get("target_location", "")
        current_loc = state.get("user_location", "")
        if target_loc and target_loc != current_loc and target_loc != "광주":
            loc_info = f"현재 위치: {current_loc} → 목적지: {target_loc}"
        elif current_loc and current_loc != "광주":
            loc_info = f"사용자 현재 위치: {current_loc}"
        else:
            loc_info = ""

        prompt = f"""사용자 요청: {state.get("user_input", "메뉴 추천해줘")}
{loc_info}

현재 날씨 정보:
{state.get("weather_info", "날씨 정보 없음")}

카카오맵 검색 결과 ({target_loc or current_loc or "광주"} 기준, 검색어: {state.get("search_keyword", "")}):
{places}

위 음식점 목록에서 날씨, 사용자 취향, 이동 거리를 고려하여 추천해주세요."""

        messages = [
            SystemMessage(content=CATEGORY_RECOMMEND_SYSTEM.format(category=category)),
            HumanMessage(content=prompt)
        ]
        response = recommend_llm.invoke(messages)
        content = response.content
        if isinstance(content, list):
            content = "".join(
                item["text"] if isinstance(item, dict) else str(item)
                for item in content
            )
        return {f"{category}_rec": content}

    category_node.__name__ = f"{category}_node"
    return category_node


def merger_node(state: LunchState) -> dict:
    weather_info = state.get("weather_info", "")
    weather_lines = weather_info.split("\n")
    weather_summary = weather_lines[1] if len(weather_lines) > 1 else weather_info
    current_loc = state.get("user_location", "")
    target_loc = state.get("target_location", "")
    user_input = state.get("user_input", "")
    detected = state.get("detected_categories") or ALL_CATEGORIES

    if target_loc and target_loc != current_loc and target_loc != "광주":
        location_str = f"📍 **현재 위치**: {current_loc} → **목적지**: {target_loc}\n"
    elif current_loc and current_loc != "광주":
        location_str = f"📍 **현재 위치**: {current_loc}\n"
    else:
        location_str = ""

    # 대화형 인트로 생성
    intro_prompt = f"""사용자 요청: {user_input}
날씨: {weather_info or "정보 없음"}
추천 카테고리: {", ".join(detected)}
{"목적지: " + target_loc if target_loc and target_loc != current_loc else ""}"""

    try:
        intro_response = nano_llm.invoke([
            SystemMessage(content=INTRO_SYSTEM),
            HumanMessage(content=intro_prompt)
        ])
        intro = intro_response.content.strip()
    except Exception:
        intro = ""

    # 결과 있는 카테고리만 출력
    sections = []
    for cat in ALL_CATEGORIES:
        rec = state.get(f"{cat}_rec", "")
        if rec:
            sections.append(rec)

    header = f"🌡️ **오늘 날씨**: {weather_summary}\n{location_str}"
    body = "\n\n---\n\n".join(sections)
    final = f"{header}\n{intro}\n\n---\n\n{body}" if intro else f"{header}\n{body}"
    return {"final_recommendation": final}


# ============================================================
# 조건부 라우팅
# ============================================================

def should_call_tool(state: LunchState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "save_weather"


# ============================================================
# 그래프 구성
# ============================================================

graph = StateGraph(LunchState)

graph.add_node("weather_agent", weather_agent_node)
graph.add_node("tools", tool_node)
graph.add_node("save_weather", save_weather_node)
graph.add_node("parse_input", parse_input_node)
graph.add_node("search_restaurants", search_restaurants_node)
graph.add_node("한식_recommender", make_category_node("한식"))
graph.add_node("중식_recommender", make_category_node("중식"))
graph.add_node("양식_recommender", make_category_node("양식"))
graph.add_node("일식_recommender", make_category_node("일식"))
graph.add_node("merger", merger_node)

graph.add_edge(START, "weather_agent")
graph.add_conditional_edges("weather_agent", should_call_tool,
                            {"tools": "tools", "save_weather": "save_weather"})
graph.add_edge("tools", "save_weather")
graph.add_edge("save_weather", "parse_input")
graph.add_edge("parse_input", "search_restaurants")

# 정적 fan-out: 각 노드 내부에서 detected_categories 확인 후 스킵
graph.add_edge("search_restaurants", "한식_recommender")
graph.add_edge("search_restaurants", "중식_recommender")
graph.add_edge("search_restaurants", "양식_recommender")
graph.add_edge("search_restaurants", "일식_recommender")

graph.add_edge("한식_recommender", "merger")
graph.add_edge("중식_recommender", "merger")
graph.add_edge("양식_recommender", "merger")
graph.add_edge("일식_recommender", "merger")

graph.add_edge("merger", END)

app = graph.compile()
