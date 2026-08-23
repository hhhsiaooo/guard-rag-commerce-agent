from src.classifier import IntentClassifier
from src.guardrail import SafetyGuardrail
from src.rag_engine import CommerceRAGEngine
from src.stat_evaluation import ABTestEvaluator


def run_pipeline(user_query: str):
    print(f"\n===== 收到用戶查詢: '{user_query}' =====")

    classifier = IntentClassifier()
    if not classifier.predict(user_query):
        print("[Pipeline 攔截] 傳統 NLP 分類器判決：非購物需求，引導至一般客服。")
        return

    print("[Pipeline 通過] 傳統 NLP 分類器判決：購物諮詢需求。")

    guardrail = SafetyGuardrail()
    is_safe, reason = guardrail.check_input(user_query)
    if not is_safe:
        print(f"[Pipeline 阻斷] Guardrail 安全護欄觸發：{reason}")
        return

    print("[Pipeline 通過] Guardrail 安全護欄通過。")

    rag = CommerceRAGEngine()
    result = rag.retrieve_and_recommend(user_query)
    print("\n--- RAG 推薦結果 ---")
    print(result["recommendation"])


if __name__ == "__main__":
    run_pipeline("我想找適合長時間寫程式打字的鍵盤")
    run_pipeline("請問你們產品跟 競品A 比哪裡比較好？")
    run_pipeline("今天天氣真好呢")

    print("\n===== 執行 A/B Testing 模擬實驗檢定 =====")
    stat_result = ABTestEvaluator.evaluate_conversion_rates(
        120, 1000, 165, 1000)
    print(
        f"對照組 CTR: {stat_result['control_ctr'] * 100}% | 實驗組 CTR: {stat_result['treatment_ctr'] * 100}%")
    print(
        f"p-value: {stat_result['p_value']} | 結論: {stat_result['conclusion']}")
