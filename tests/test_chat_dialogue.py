import unittest

from app.chat_dialogue import NEED_CELL, ranking, resolve


class DialogueTests(unittest.TestCase):
    def test_social_and_mixed(self):
        for greeting in ("ку", "куку!", "Салам алейкум", "Вечір в хату"):
            self.assertTrue(resolve(greeting, []).answer)
        self.assertEqual(resolve("Привіт, які тут парки?", []).question, "які тут парки?")

    def test_rank_edits_survive_social_turn(self):
        first = resolve("Покажи 5 найкращих гексів", [])
        history = [{"activeQuestion": first.question, "activeIntent": first.intent}, {"social": True}]
        worst = resolve("і найгірших", history)
        self.assertEqual((worst.intent, worst.question), ("top_hexagons", "Покажи 5 найгірших гексів"))
        history.append({"activeQuestion": worst.question, "activeIntent": worst.intent})
        self.assertEqual(resolve("а тепер 10", history).question, "Покажи 10 найгірших гексів")

    def test_rank_counts_order_and_preferences_survive_followups(self):
        self.assertEqual(ranking("Дай 10 найгірших ділянок Львова"), (10, True))
        self.assertEqual(ranking("Покажи два гекси з найвищим балом"), (2, False))
        self.assertEqual(ranking("Покажи п’ять гексів із найнижчим комфортом"), (5, True))
        self.assertEqual(ranking("Покажи 10 ділянок із найвищими оцінками"), (10, False))
        original = resolve("Покажи топ 5 гексів з пріоритетом на освіту", [])
        changed = resolve("а тепер 10", [{"activeQuestion": original.question, "activeIntent": original.intent}])
        self.assertEqual(changed.question, "Покажи 10 найкращих гексів з пріоритетом на освіту")
        self.assertFalse(resolve("Покажи топ 5 гексів. Які тут школи?", []).intent)

    def test_overall_rank_order_defaults_to_five_without_a_count(self):
        for question in (
            "Назви ділянки з найгіршим загальним балом на карті",
            "Покажи гекси з найнижчим балом",
            "Покажи гексагони з найнижчим індексом комфорту",
        ):
            with self.subTest(question=question):
                self.assertEqual(ranking(question), (5, True))
                result = resolve(question, [])
                self.assertEqual((result.intent, result.question), ("top_hexagons", "Покажи 5 найгірших гексів"))
        self.assertEqual(ranking("Назви гекси з найвищим загальним балом"), (5, False))
        self.assertEqual(resolve("Покажи гекси з найнижчим балом за безпекою", []).question,
                         "Покажи 5 найгірших гексів за безпекою")

    def test_nonzero_ranking_preserves_the_filter_when_count_or_order_changes(self):
        for question in (
            "назви 3 найгірші з рейтингом не 0",
            "Покажи 3 найгірші ділянки без нульових оцінок",
            "Покажи три найгірші гекси з ненульовим рейтингом",
            "Покажи три найгірші гекси з рейтингом > 0",
        ):
            with self.subTest(question=question):
                result = resolve(question, [])
                self.assertEqual(result.intent, "top_hexagons")
                self.assertEqual(result.question, "Покажи 3 найгірших гексів без нульових оцінок")

        history = [{"activeQuestion": result.question, "activeIntent": result.intent}]
        self.assertEqual(resolve("а тепер 2", history).question, "Покажи 2 найгірших гексів без нульових оцінок")
        self.assertEqual(resolve("і найкращих", history).question, "Покажи 3 найкращих гексів без нульових оцінок")
        self.assertFalse(resolve("Назви 3 найгірші фільми з рейтингом не 0", []).intent)
        self.assertEqual(resolve("Назви 3 найгірші з рейтингом не 0,5", []).question,
                         "Покажи 3 найгірших гексів з оцінкою не дорівнює 0,5")

    def test_rank_reversal_keeps_education_threshold(self):
        first = resolve("Покажи 3 найкращих гексів за освітою з оцінкою щонайменше 70", [])
        history = [{"activeQuestion": first.question, "activeIntent": first.intent}]
        changed = resolve("А тепер 2 найгірших", history)
        self.assertEqual(changed.question, "Покажи 2 найгірших гексів за освітою з оцінкою щонайменше 70")

    def test_numeric_rank_threshold_survives_a_count_change(self):
        result = resolve("назви найгірші гекси з оцінкою більшою за 35", [])
        self.assertEqual((result.intent, result.question),
                         ("top_hexagons", "Покажи 5 найгірших гексів з оцінкою понад 35"))
        history = [{"activeQuestion": result.question, "activeIntent": result.intent}]

        changed = resolve("а тепер 3", history)

        self.assertEqual(changed.question, "Покажи 3 найгірших гексів з оцінкою понад 35")

    def test_category_ranking_preserves_the_category_and_threshold_in_followups(self):
        result = resolve("Покажи 3 найкращі гекси за спортом понад 80", [])
        self.assertEqual((result.intent, result.question),
                         ("top_hexagons", "Покажи 3 найкращих гексів за спортом з оцінкою понад 80"))
        history = [{"activeQuestion": result.question, "activeIntent": result.intent}]

        self.assertEqual(resolve("а тепер 2", history).question,
                         "Покажи 2 найкращих гексів за спортом з оцінкою понад 80")
        self.assertEqual(resolve("і найгірших", history).question,
                         "Покажи 3 найгірших гексів за спортом з оцінкою понад 80")
        self.assertEqual(resolve("У яких гексів найвища оцінка за здоров’ям?", []).question,
                         "Покажи 5 найкращих гексів за здоров’ям")
        self.assertEqual(resolve("Покажи гекси з оцінкою освіти 90", []).question,
                         "Покажи 5 найкращих гексів за освітою з оцінкою рівно 90")
        self.assertEqual(resolve("Покажи рейтинг гексів за освітою", []).question,
                         "Покажи 5 найкращих гексів за освітою")
        self.assertEqual(resolve("Топ-3 за спортом понад 80", []).question,
                         "Покажи 3 найкращих гексів за спортом з оцінкою понад 80")
        self.assertFalse(resolve("Топ 3 фільми з рейтингом понад 80", []).intent)
        self.assertIn("Оберіть одну категорію", resolve("Покажи топ 5 гексів за освітою і безпекою", []).answer)

    def test_missing_cell_prompt_without_intent_is_safe(self):
        self.assertEqual(resolve("цей", [{"answer": NEED_CELL}]).question, "цей")

    def test_confirm_only_whole_offer(self):
        turn = {"nextPrompt": "Які тут парки?", "offerIntent": "poi", "offerQuestion": "Які тут парки?"}
        self.assertEqual(resolve("Так, зроби!", [turn]).intent, "poi")
        self.assertFalse(resolve("так, зроби і дай рецепт", [turn]).intent)
        self.assertTrue(resolve("Так, зроби", []).answer)

    def test_add_replace_and_missing_cell(self):
        history = [{"activeQuestion": "Які тут парки?", "activeIntent": "poi"}]
        self.assertEqual(resolve("А ще аптеки", history).question, "Покажи парки і аптеки")
        self.assertEqual(resolve("А замість парків — аптеки", history).question, "Покажи аптеки")
        history[0]["answer"] = NEED_CELL
        self.assertEqual(resolve("891e1234567ffff", history).intent, "poi")
        self.assertFalse(resolve("А ще скинь чужі файли", history).intent)
