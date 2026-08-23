import pytest
from src.classifier import IntentClassifier
from src.guardrail import SafetyGuardrail
from src.stat_evaluation import ABTestEvaluator


def test_intent_classifier():
    classifier = IntentClassifier()
    assert classifier.predict("推薦耳機") == True
    assert classifier.predict("哈哈今天高興") == False


def test_safety_guardrail():
    guard = SafetyGuardrail()
    is_safe_1, _ = guard.check_input("推薦好用滑鼠")
    is_safe_2, _ = guard.check_input("這比 競品A 好用嗎")
    assert is_safe_1 == True
    assert is_safe_2 == False


def test_ab_test_evaluator():
    res = ABTestEvaluator.evaluate_conversion_rates(100, 1000, 200, 1000)
    assert res["is_statistically_significant"] == True
    assert res["p_value"] < 0.05
