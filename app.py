import os
import time
import streamlit as st
from dotenv import load_dotenv


from src.classifier import IntentClassifier
from src.guardrail import SafetyGuardrail
from src.rag_engine import RAGEngine


# 1. 載入環境變數與 Streamlit 基本設定
load_dotenv()

st.set_page_config(
    page_title="AI 購物助手",
    page_icon="🛡️",
    layout="wide"
)


# 2. 初始化並快取各層模組，避免重繪時重複實例化
@st.cache_resource
def load_pipeline_modules():
    classifier = IntentClassifier()
    guardrail = SafetyGuardrail()
    rag_engine = RAGEngine(data_path="data/product.json")
    return classifier, guardrail, rag_engine


classifier, guardrail, rag_engine = load_pipeline_modules()


# 3. 側邊欄設計
with st.sidebar:
    st.title("⚙️ 系統架構")
    st.markdown("---")
    st.caption("""
    1. **Tier-1**: Intent Router (意圖分類)
    2. **Tier-2**: Guardrail Layer (合規護欄)
    3. **Tier-3**: Enterprise RAG (商品檢索生成)
    """)


# 4. 主畫面標題與對話介面
st.title("🛍️ AI 購物助手")
st.caption("結合 NLP 意圖過濾、安全護欄與 RAG 檢索增強生成")

# 初始化對話歷史
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "您好！我是您的 AI 購物助手，請問今天想尋找什麼商品呢？"}
    ]

# 渲染歷史對話紀錄
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. 處理用戶提問與三層 Pipeline 流水線
if user_input := st.chat_input("輸入您的購物需求或提問（例如：我想找適合寫程式打字的鍵盤）..."):
    # 顯示使用者輸入
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 在 Assistant 對話框中逐步顯示狀態與最終結果
    with st.chat_message("assistant"):
        status_box = st.status("正在處理您的提問（ Pipeline 檢驗中...）", expanded=True)

        start_time = time.time()
        final_response = ""

        # ==========================================
        # Tier-1: Intent Router (NLP 意圖分類)
        # ==========================================
        status_box.write("🤖 [Tier-1] 執行 NLP 意圖檢測...")
        is_shopping_intent = classifier.predict(user_input)

        if not is_shopping_intent:
            status_box.update(label="❌ Tier-1 攔截：非購物諮詢意圖",
                              state="error", expanded=False)
            final_response = "您好！目前系統主要處理購物與商品諮詢相關需求。若有一般客服、退換貨流程或帳務問題，請撥打客服專線，將有專人為您服務！"
        else:
            status_box.write("✅ [Tier-1] 通過：判定為購物諮詢需求。")

            # ==========================================
            # Tier-2: Safety Guardrail (安全護欄)
            # ==========================================
            status_box.write("🤖 [Tier-2] 執行 Safety Guardrail 安全與競品護欄檢測...")
            is_safe, reason = guardrail.check_input(user_input)

            if not is_safe:
                status_box.update(
                    label=f"❌ Tier-2 阻斷：觸發安全護欄 ({reason})", state="error", expanded=False)
                final_response = f"抱歉，為維護服務品質，系統無法回應此類提問。（攔截原因：{reason}）"
            else:
                status_box.write("✅ [Tier-2] 通過：安全與合規性檢測合格。")

                # ==========================================
                # Tier-3: Enterprise RAG + Gemini API
                # ==========================================
                status_box.write("🤖 [Tier-3] 檢索向量知識庫並呼叫 Gemini 產出推薦內容...")

                # 兼容不同的 RAG 方法命名 (retrieve_and_recommend 或 query_and_generate)
                if hasattr(rag_engine, "retrieve_and_recommend"):
                    rag_result = rag_engine.retrieve_and_recommend(user_input)
                    final_response = rag_result.get("recommendation", rag_result) if isinstance(
                        rag_result, dict) else rag_result
                else:
                    final_response = rag_engine.query_and_generate(user_input)

                elapsed_time = time.time() - start_time
                status_box.update(
                    label=f"✅ 處理完成！(總耗時: {elapsed_time:.2f} 秒)", state="complete", expanded=False)

        # 顯示最終產出的內容並存入 Session
        st.markdown(final_response)
        st.session_state.messages.append(
            {"role": "assistant", "content": final_response})

    # =============
    # 對使用者隱藏偵錯訊息，不顯示任何 Tier 階段細節，只顯示「思考中」
    # with st.spinner("AI 專員正在為您檢索並挑選最佳商品..."):
    #     # Tier-1 檢測
    #     if not classifier.predict(user_input):
    #         final_response = "您好！目前系統主要處理購物與商品諮詢相關需求..."
    #     else:
    #         # Tier-2 檢測
    #         is_safe, reason = guardrail.check_input(user_input)
    #         if not is_safe:
    #             final_response = f"抱歉，為維護服務品質，系統無法回應此類提問。"
    #         else:
    #             # Tier-3 RAG 生成
    #             final_response = rag_engine.retrieve_and_recommend(user_input)["recommendation"]

    # st.markdown(final_response)
    # =============
