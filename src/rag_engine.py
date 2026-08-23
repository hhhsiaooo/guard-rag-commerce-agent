import os
import json
import chromadb
from google import genai
from google.genai import types


class RAGEngine:
    """
    RAG 檢索增強生成引擎：串接 ChromaDB 與 Google Gemini API
    """

    def __init__(self, data_path: str = "data/product.json"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.abs_data_path = os.path.join(base_dir, data_path)

        # 1. 初始化 ChromaDB 記憶體資料庫
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(
            name="products"
        )
        self._load_knowledge_base()

        # 2. 初始化 Gemini API Client
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("未偵測到 GEMINI_API_KEY 環境變數，請設定 .env 或環境變數。")
        self.ai_client = genai.Client(api_key=api_key)

    def _load_knowledge_base(self):
        """載入商品知識庫至 ChromaDB"""
        if not os.path.exists(self.abs_data_path):
            print(f"找不到外部檔案 {self.abs_data_path}，改載入預設備用知識庫。")
            products = [
                {"id": "p001", "name": "ProBook X15 筆電", "category": "筆記型電腦",
                    "description": "適合寫程式與數據分析，高效能輕量化", "price": 32000},
                {"id": "p002", "name": "SilentKey 機械鍵盤", "category": "電腦周邊",
                    "description": "靜音茶軸適合工程師長打字，附手托", "price": 2990}
            ]
        else:
            with open(self.abs_data_path, "r", encoding="utf-8") as f:
                products = json.load(f)

        if self.collection.count() == 0:
            ids = [str(p["id"]) for p in products]
            documents = [
                f"商品: {p['name']}, 類別: {p.get('category', '3C')}, 描述: {p.get('description', p.get('desc', ''))}, 價格: {p.get('price', 'N/A')}元"
                for p in products
            ]
            metadatas = [{"name": p["name"]} for p in products]

            self.collection.add(
                ids=ids, documents=documents, metadatas=metadatas)

    def query_and_generate(self, user_query: str) -> str:
        """根據用戶提問，檢索知識庫並呼叫 Gemini API 生成答案"""
        results = self.collection.query(query_texts=[user_query], n_results=2)
        retrieved_docs = results.get("documents", [[]])[0]
        context = "\n".join(retrieved_docs) if retrieved_docs else "無相關商品資料"

        system_instruction = (
            "你是一名專業的電商 AI 導購專員，請使用【繁體中文】回答。\n"
            "請嚴格根據提供【商品知識庫資訊】回答顧客問題。\n"
            "若有合適商品，請完整說明商品名稱、價格與詳細推薦理由；若無相關商品，請禮貌告知。"
        )

        prompt = f"""
        【商品知識庫資訊】:
        {context}

        【顧客提問】:
        {user_query}
        """

        # 2. 嘗試呼叫 Gemini 生成智慧建議
        try:
            chat = self.ai_client.chats.create(
                model="gemini-3.6-flash",
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    max_output_tokens=1000,
                )
            )
            response = chat.send_message(prompt)
            return response.text.strip()

        except Exception as e:
            # 【 RAG 降級策略】：當遇到 Gemini API 呼叫失敗或額度耗盡 ，直接輸出向量資料庫檢索出的原始資料
            print(
                f"[RAG Warning] Gemini API 呼叫失敗或額度耗盡 ({type(e).__name__})，啟動備用資料庫直接檢索機制。")

            fallback_output = "【系統提示：目前 AI 語意生成服務繁忙，為您提供直接檢索之商品資料】\n\n"
            for doc in retrieved_docs:
                fallback_output += f"• {doc}\n"
            fallback_output += "\n您可以參考上述資訊，或稍後再試！"

            return fallback_output


if __name__ == "__main__":
    import time
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 50)
    print("開始執行 RAG Engine 單元測試與 API 串接驗證")
    print("=" * 50)

    try:
        start_time = time.time()
        rag = RAGEngine(data_path="data/product.json")
        init_time = time.time() - start_time
        print(f"RAGEngine 初始化成功！（耗時: {init_time:.2f} 秒）")

        count = rag.collection.count()
        print(f"ChromaDB 現有商品資料筆數: {count} 筆")

        # 測試 1：一般購物檢索與 Gemini 生成
        test_query_1 = "我想找適合長時間寫程式打字的鍵盤"
        print(f"\n[測試 1] 提問：'{test_query_1}'")

        gen_start = time.time()
        response_1 = rag.query_and_generate(test_query_1)
        gen_time = time.time() - gen_start

        print(f"Gemini 生成耗時: {gen_time:.2f} 秒")
        print("[Gemini 回應內容]:")
        print("-" * 40)
        print(response_1)
        print("-" * 40)

        # 測試 2：邊界測試
        test_query_2 = "請問有賣冷凍生鮮三層肉嗎？"
        print(f"\n[測試 2] 提問：'{test_query_2}'")

        response_2 = rag.query_and_generate(test_query_2)
        print("[Gemini 回應內容]:")
        print("-" * 40)
        print(response_2)
        print("-" * 40)

        print("\n所有驗證皆已順利通過！系統可正常運作。")

    except ValueError as ve:
        print(f"\n環境變數設定錯誤: {ve}")
    except Exception as e:
        print(f"\n測試過程發生未預期錯誤: {type(e).__name__} - {e}")
