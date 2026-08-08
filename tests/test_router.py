from rabbai.router import DEEP, OPS, classify


class TestModeOverrides:
    def test_learning_is_always_deep(self):
        assert classify("ok", "learning").tier == DEEP

    def test_reminder_is_always_ops(self):
        # Even a theological-sounding reminder stays cheap.
        assert classify("what is the nature of the soul", "reminder").tier == OPS

    def test_quiz_and_recap_are_ops(self):
        assert classify("anything", "quiz").tier == OPS
        assert classify("anything", "recap").tier == OPS


class TestChatClassification:
    def test_theology_routes_deep(self):
        for q in [
            "What does the Rambam hold about the soul?",
            "Why was I born Jewish?",
            "Explain tzimtzum",
            "What happens after death according to Tanya?",
        ]:
            assert classify(q).tier == DEEP, q

    def test_operational_routes_ops(self):
        for q in [
            "remind me tomorrow",
            "did I daven today?",
            "what's next",
            "yes",
            "thanks",
        ]:
            assert classify(q).tier == OPS, q

    def test_hebrew_forces_deep(self):
        assert classify("what does חסד mean here").tier == DEEP

    def test_long_question_routes_deep(self):
        long_q = " ".join(["something"] * 30)
        assert classify(long_q).tier == DEEP

    def test_short_open_question_routes_deep(self):
        assert classify("How should I understand this verse?").tier == DEEP

    def test_empty_routes_ops(self):
        assert classify("").tier == OPS
        assert classify("   ").tier == OPS

    def test_routing_carries_a_reason(self):
        assert classify("Explain the Rambam's view").reason
