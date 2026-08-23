import numpy as np
from scipy import stats


class ABTestEvaluator:
    @staticmethod
    def evaluate_conversion_rates(control_clicks: int, control_total: int,
                                  treatment_clicks: int, treatment_total: int,
                                  alpha: float = 0.05) -> dict:
        obs = np.array([
            [control_clicks, control_total - control_clicks],
            [treatment_clicks, treatment_total - treatment_clicks]
        ])
        chi2, p_value, dof, ex = stats.chi2_contingency(obs)
        control_ctr = control_clicks / control_total
        treatment_ctr = treatment_clicks / treatment_total
        is_significant = bool(p_value < alpha)

        return {
            "control_ctr": round(control_ctr, 4),
            "treatment_ctr": round(treatment_ctr, 4),
            "p_value": round(float(p_value), 5),
            "is_statistically_significant": is_significant,
            "conclusion": "新模型顯著提升轉換率 (p < 0.05)" if is_significant and treatment_ctr > control_ctr
                          else "兩組無顯著差異"
        }
