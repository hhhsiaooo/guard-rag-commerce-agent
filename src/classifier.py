import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class IntentClassifier:
    """
    Tier-1 意圖分類器 (Jieba + TF-IDF + Logistic Regression)
    透過中文分詞將特徵聚焦於實體名詞與動詞，提升少量數據下的泛化能力。
    """

    def __init__(self, confidence_threshold: float = 0.60):
        # 信心度閾值：若模型預測機率低於此值，視為無法明確判定的模糊查詢
        self.confidence_threshold = confidence_threshold
        # 定義停用詞，移除無意義的虛詞，避免稀釋特徵權重
        self.stopwords = {"的", "了", "和", "是", "就", "都", "而", "及",
                          "與", "著", "或", "一個", "沒有", "我們", "你們", "嗎", "呢", "吧", "啊"}

        # 自訂 tokenizer，結合 jieba 斷詞與停用詞過濾
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._chinese_tokenizer,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        # 加上 L2 正則化與平滑處理，防止小樣本過擬合 (Overfitting)
        self.model = LogisticRegression(C=2.0, solver="lbfgs")
        self._train_model()

    def _chinese_tokenizer(self, text: str) -> list[str]:
        """使用 Jieba 進行中文分詞並過濾停用詞"""
        words = jieba.cut(text)
        return [w for w in words if w.strip() and w not in self.stopwords]

    def _train_model(self):
        """
        擴充電商與閒聊情境語句
        """
        training_data = [
            # --- 類別 0: 閒聊、問候、非購物需求 ---
            ("你好", 0), ("哈囉", 0), ("早安", 0), ("午安", 0), ("晚安", 0),
            ("今天天氣真好呢", 0), ("今天天氣很好", 0), ("你是誰", 0), ("你會做什麼", 0),
            ("哈哈哈哈哈", 0), ("謝謝你", 0), ("感恩", 0), ("再見", 0), ("講個笑話", 0),
            ("今天幾號", 0), ("我想找人聊天", 0), ("吃飽了嗎", 0), ("真的假的", 0), ("辛苦了", 0),

            # --- 類別 1: 電商購物、規格、推薦、價格與售後 ---
            ("我想找適合長時間寫程式打字的鍵盤", 1),
            ("我想買筆電", 1), ("推薦鍵盤", 1), ("這款耳機多少錢", 1), ("有折扣嗎", 1),
            ("適合程式員的配備", 1), ("輕量化筆記型電腦", 1), ("靜音機械鍵盤", 1),
            ("這台螢幕畫質好嗎", 1), ("保固期限多久", 1), ("可以退貨嗎", 1),
            ("運費怎麼算", 1), ("有現貨嗎", 1), ("顯示卡規格", 1), ("比較這兩款產品", 1),
            ("求推薦電競滑鼠", 1), ("請問你們產品跟競品A比哪裡比較好", 1)
        ]
        texts, labels = zip(*training_data)
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def predict_with_confidence(self, text: str) -> dict:
        """
        預測輸入文字的意圖，並輸出機率與信心度評估
        """
        X_test = self.vectorizer.transform([text])

        # 取得屬於各類別的機率值 [P(Class=0), P(Class=1)]
        probabilities = self.model.predict_proba(X_test)[0]
        # 屬於「購物諮詢」的機率
        shopping_prob = probabilities[1]
        # 計算最高信心度
        max_confidence = float(np.max(probabilities))

        # 判斷邏輯：若最高信心度低於門檻，視為模糊案例
        if max_confidence < self.confidence_threshold:
            decision = "AMBIGUOUS"
            is_shopping = True  # 模糊案例目前仍放行給 RAG 處理
        else:
            is_shopping = bool(shopping_prob >= 0.5)
            decision = "SHOPPING" if is_shopping else "CHAT"

        return {
            "is_shopping": is_shopping,
            "confidence": round(max_confidence, 4),
            "shopping_probability": round(shopping_prob, 4),
            "decision": decision
        }

    def predict(self, text: str) -> bool:
        result = self.predict_with_confidence(text)
        return result["is_shopping"]


if __name__ == "__main__":
    clf = IntentClassifier(confidence_threshold=0.6)

    test_queries = [
        "我想找打字舒服的鍵盤",        # 未知案例 ->預期：SHOPPING
        "今天心情有點不好",            # 未知案例 ->預期：CHAT
        "吃飽了嗎",                    # 預期：CHAT
        "這台螢幕畫質好嗎",            # 預期：SHOPPING
        "火星上有賣筆電嗎"             # 未知案例 ->預期：CHAT
    ]

    for q in test_queries:
        res = clf.predict_with_confidence(q)
        print(
            f"查詢: '{q}' -> 判決: {res['decision']} | 信心度: {res['confidence']} | 放行: {res['is_shopping']}")
