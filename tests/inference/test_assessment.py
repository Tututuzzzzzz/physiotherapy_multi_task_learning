import unittest

import numpy as np

from rehab_mtl.inference.assessment import TASK_LABELS, assess


def probabilities(**overrides):
    base = {
        "exercise": [0.9, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
        "exercise_error_class": [0.7, 0.1, 0.1, 0.1],
        "global_evaluation": [0.7, 0.2, 0.05, 0.05],
        "error_type": [0.6, 0.1, 0.1, 0.1, 0.1],
        "severity": [0.8, 0.2],
        "body_part": [0.1, 0.7, 0.1, 0.1],
    }
    base.update(overrides)
    return {task: np.asarray(values) for task, values in base.items()}


class TestAssess(unittest.TestCase):
    def test_thu_tu_nhan_lay_tu_label_maps(self):
        self.assertEqual(
            TASK_LABELS["exercise"],
            ("CTK", "ELK", "RTK", "SFL", "SFR", "SAL", "SAR", "SFE", "SER", "SIR", "SCR"),
        )
        self.assertEqual(TASK_LABELS["global_evaluation"][0], "Correct")
        self.assertEqual(TASK_LABELS["error_type"][0], "none")

    def test_diem_ket_hop_do_dung_va_quality_strict_mode(self):
        result = assess(
            probabilities(), quality=0.9, expected_exercise="CTK", scoring_mode="strict"
        )

        # độ đúng = (0.7/0.9 + 0.7/0.8 + 0.6/0.7) / 3 = 83.66
        self.assertAlmostEqual(result["correctness"], 83.7, places=1)
        self.assertEqual(result["quality"], 90.0)
        self.assertAlmostEqual(result["score"], 86.8, places=1)
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertIsNone(result["error"])
        self.assertEqual(result["warnings"], [])

    def test_strict_mode_khong_co_quality_thi_diem_bang_do_dung(self):
        result = assess(probabilities(), quality=None, scoring_mode="strict")
        self.assertIsNone(result["quality"])
        self.assertEqual(result["score"], result["correctness"])

    def test_penalty_dong_tac_dung_thang_diem_90_100(self):
        result = assess(probabilities(), quality=None)
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertIsNone(result["error"])
        # Độ đúng 83.7 -> chuẩn hóa theo (83.7 - 40) / 60 -> 90 + 10 * 0.728 = 97.3
        self.assertAlmostEqual(result["score"], 97.3, places=1)
        self.assertEqual(result["grade"], "Tốt")

    def test_penalty_dong_tac_dung_ket_hop_quality(self):
        result = assess(probabilities(), quality=0.9, expected_exercise="CTK")
        self.assertEqual(result["verdict"], "ĐÚNG")
        # 0.5 * 97.3 + 0.5 * 90.0 = 93.6
        self.assertAlmostEqual(result["score"], 93.6, places=1)
        self.assertEqual(result["grade"], "Tốt")

    def test_cham_chuoc_loi_nhe_do_tin_cay_thap_thang_diem_70_85(self):
        # Tầng 2: correctness < pass_score (40), error_conf < 0.40, SmallError, correctness >= 30
        # -> Châm chước chấm là ĐÚNG (Khá/Đạt), lỗi chuyển thành nhắc nhở nhẹ trong warnings
        result = assess(
            probabilities(
                exercise_error_class=[0.3, 0.3, 0.2, 0.2],
                global_evaluation=[0.25, 0.65, 0.05, 0.05],
                error_type=[0.2, 0.3, 0.2, 0.2, 0.1],
                severity=[0.84, 0.16],
                body_part=[0.1, 0.74, 0.08, 0.08],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertTrue(result["passed"])
        self.assertIsNone(result["error"])
        self.assertTrue(any("Nhắc nhở nhẹ" in w for w in result["warnings"]))
        self.assertGreaterEqual(result["score"], 70.0)
        self.assertLessEqual(result["score"], 85.0)
        self.assertIn(result["grade"], ("Khá", "Đạt"))

    def test_bat_loi_sai_khi_loi_nhe_nhung_error_conf_cao(self):
        # Tầng 3: error_conf >= 0.40 rõ ràng -> Vẫn bắt SAI dù là SmallError
        result = assess(
            probabilities(
                exercise_error_class=[0.2, 0.5, 0.15, 0.15],
                global_evaluation=[0.2, 0.7, 0.05, 0.05],
                error_type=[0.2, 0.5, 0.1, 0.1, 0.1],
                severity=[0.85, 0.15],
                body_part=[0.1, 0.7, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["severity"], "SmallError")
        self.assertGreaterEqual(result["error"]["error_type_confidence"], 0.40)

    def test_bat_loi_sai_khi_do_dung_duoi_30(self):
        # Tầng 3: correctness < 30.0 -> Bắt SAI dù error_conf thấp
        result = assess(
            probabilities(
                exercise_error_class=[0.1, 0.3, 0.3, 0.3],
                global_evaluation=[0.1, 0.7, 0.1, 0.1],
                error_type=[0.1, 0.25, 0.25, 0.25, 0.15],
                severity=[0.8, 0.2],
                body_part=[0.1, 0.7, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertFalse(result["passed"])
        self.assertLess(result["correctness"], 30.0)
        self.assertIsNotNone(result["error"])

    def test_penalty_loi_nang_thang_diem_30_50(self):
        # Lỗi nặng LargeError chiếm ưu thế (90%)
        result = assess(
            probabilities(
                exercise_error_class=[0.1, 0.6, 0.2, 0.1],
                global_evaluation=[0.1, 0.7, 0.1, 0.1],
                error_type=[0.1, 0.6, 0.1, 0.1, 0.1],
                severity=[0.1, 0.9],
                body_part=[0.1, 0.7, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["severity"], "LargeError")
        self.assertGreaterEqual(result["score"], 30.0)
        self.assertLessEqual(result["score"], 50.0)
        self.assertIn(result["grade"], ("Chưa đạt", "Kém"))

    def test_dong_tac_tren_40_la_dung_thang_diem_90_100(self):
        # Tầng 1: correctness >= pass_score (40.0) -> ĐÚNG (thang 90-100)
        # Độ đúng khoảng 45% (vốn bị coi là SAI ở ngưỡng 50 cũ, nay đạt ở ngưỡng 40 mới)
        result = assess(
            probabilities(
                exercise_error_class=[0.35, 0.35, 0.15, 0.15],
                global_evaluation=[0.35, 0.45, 0.1, 0.1],
                error_type=[0.35, 0.35, 0.1, 0.1, 0.1],
            ),
            quality=None,
        )
        self.assertGreaterEqual(result["correctness"], 40.0)
        self.assertEqual(result["verdict"], "ĐÚNG")
        self.assertTrue(result["passed"])
        self.assertIsNone(result["error"])
        self.assertGreaterEqual(result["score"], 90.0)

    def test_quality_cao_khong_lam_lan_tap_sai_thanh_dung(self):
        result = assess(
            probabilities(
                exercise_error_class=[0.1, 0.1, 0.1, 0.7],
                global_evaluation=[0.1, 0.2, 0.6, 0.1],
                error_type=[0.1, 0.1, 0.1, 0.6, 0.1],
                severity=[0.3, 0.7],
                body_part=[0.1, 0.1, 0.1, 0.7],
            ),
            quality=0.95,
        )
        self.assertEqual(result["verdict"], "SAI")
        error = result["error"]
        self.assertEqual(error["error_type"], "Error3")
        self.assertEqual(error["reason"], "Incomplete")
        self.assertEqual(error["body_part"], "LeftArm")
        self.assertEqual(error["severity"], "LargeError")
        self.assertIn("tay trái", error["message"])

    def test_tra_ve_sai_khi_du_doan_khac_bai_da_chon(self):
        result = assess(
            probabilities(exercise=[0.1, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
            expected_exercise="CTK",
        )
        self.assertEqual(result["exercise"], "ELK")
        self.assertEqual(result["verdict"], "SAI")
        self.assertIs(result["passed"], False)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["grade"], "Kém")
        self.assertEqual(result["failure_reason"], "exercise_mismatch")
        self.assertEqual(result["expected_exercise"], "CTK")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["error_type"], "WrongExercise")
        self.assertTrue(any("CTK" in warning for warning in result["warnings"]))

    def test_canh_bao_sai_khi_do_tin_cay_bai_tap_thap(self):
        result = assess(
            probabilities(exercise=[0.4, 0.35, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]),
            expected_exercise="CTK",
        )
        self.assertEqual(result["verdict"], "SAI")
        self.assertIs(result["passed"], False)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["grade"], "Kém")
        self.assertEqual(result["failure_reason"], "unknown_exercise")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["error_type"], "UnknownExercise")
        self.assertTrue(any("không khớp" in warning for warning in result["warnings"]))

    def test_cham_bai_tap_intelli_rehab_theo_phuong_phap_2(self):
        result = assess(
            probabilities(
                exercise=[0.01, 0.01, 0.01, 0.88, 0.03, 0.02, 0.02, 0.02],  # SFL
                exercise_error_class=[0.1, 0.7, 0.1, 0.1],  # Error1
                global_evaluation=[0.1, 0.75, 0.1, 0.05],  # Incorrect
                error_type=[0.1, 0.7, 0.1, 0.05, 0.05],  # Error1
                severity=[0.2, 0.8],  # LargeError
                body_part=[0.05, 0.05, 0.1, 0.8],  # LeftArm
            ),
            quality=0.40,
            expected_exercise="SFL",
        )
        self.assertEqual(result["exercise"], "SFL")
        self.assertEqual(result["verdict"], "SAI")
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["error"]["error_type"], "Error1")
        self.assertEqual(result["error"]["body_part"], "LeftArm")
        self.assertIn("vai trái", result["error"]["description"])


if __name__ == "__main__":
    unittest.main()
