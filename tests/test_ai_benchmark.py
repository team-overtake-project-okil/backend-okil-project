"""Run the OKIL conversation benchmark with python tests/test_ai_benchmark.py.

The live run uses the chat service, PostgreSQL and the configured providers.
Pytest exercises the dataset, dialogue state and reports without network access.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CELLS = {"home": "891e768912fffff", "other": "891e7689e8fffff"}
# A map profile with a real preference and two disabled categories. Only the
# transport question needs a live travel-time estimate.
WEIGHTS = {
    "health": 1, "study": 1, "daily": 1, "sport": 3,
    "enjoyment": 1, "food": 0, "security": 1, "mobility": 0,
}


def make_cases() -> list[dict[str, Any]]:
    path = Path(__file__).with_name("ai_benchmark_cases.json")
    cases = json.loads(path.read_text(encoding="utf-8"))
    for index, case in enumerate(cases, 1):
        case["id"] = f"{index:02d}"
        case["expected_intent"] = case["intent"]
        case["user_weights"] = {**WEIGHTS, "mobility": int(case.get("mobility", False))}
        selected = case.get("selected")
        case["selected_hex_id"] = CELLS[selected] if selected else None
        expected = case.get("expected_cell", selected if case["intent"] else None)
        case["expected_hex_id"] = CELLS[expected] if expected else None
    return cases


def _nearest(place, label):
    if place is None:
        return f"{label} — у радіусі пошуку немає записів."
    name = f"«{place['name']}»" if place.get("name") else "без назви"
    return f"{label} {name} — {place['distance_m']} м від центру ділянки."


def _difference(first, second, *, comparison=False):
    if first == second:
        return "Обидві ділянки мають однаковий бал." if comparison else "Індекс не змінився."
    if comparison:
        leader = "поточної" if first > second else "попередньої"
        return f"Різниця в балах — {abs(first - second)} на користь {leader} ділянки."
    return f"Зміна в балах — {first - second:+d}."


def _reference_values(rows, places, leisure_types, routes, mobility_score):
    """Derive expected facts independently of the predicted intent and chat text."""
    import h3

    from app.category_narratives.config import CATEGORY_NAMES, TYPE_NAMES
    from app.rounding import round_final
    from app.scoring import calculate_overall_rating

    cells = {row["h3_id"]: row for row in rows}
    values = {"distances": {}}
    nearest = {}
    for key, cell in CELLS.items():
        if cell not in cells:
            raise ValueError(f"Benchmark cell {cell} is missing from the configured database.")
        row = cells[cell]
        values[f"{key}_total"] = calculate_overall_rating(row, WEIGHTS)
        for category in ("daily", "study", "sport"):
            values[f"{key}_{category}"] = round_final(row[category] or 0)
        nearest[key] = {}
        for place in places[key]:  # get_poi_information sorts by distance.
            nearest[key].setdefault(place["type"], place)
        values["distances"][cell] = {kind: place["distance_m"] for kind, place in nearest[key].items()}
        values[f"{key}_school"] = _nearest(nearest[key].get("school"), "Найближча школа")
        values[f"{key}_kindergarten"] = _nearest(nearest[key].get("kindergarten"), "Найближчий садочок")

    for key in ("study", "total"):
        values[f"{key}_comparison"] = _difference(values[f"other_{key}"], values[f"home_{key}"], comparison=True)
    home = cells[CELLS["home"]]
    for key, weights in (
        ("family", {**WEIGHTS, "study": 4, "sport": 0}),
        ("pair", {"study": 1, "sport": 1}),
    ):
        total = calculate_overall_rating(home, weights)
        values[f"{key}_total"] = total
        values[f"{key}_change"] = _difference(total, values["home_total"])

    values["supermarket"] = _nearest(nearest["home"].get("supermarket"), "Найближчий супермаркет")
    values["pharmacy"] = _nearest(nearest["home"].get("pharmacy"), "Найближча аптека")
    values["stop"] = _nearest(nearest["other"].get("gtfs_stop"), "Найближча зупинка")
    values["mobility"] = (
        f"Мобільність оцінено у {round_final(mobility_score)}/100."
        if mobility_score is not None else "Зараз бал мобільності недоступний."
    )
    lines = [f"- {stop} — {', '.join(numbers)}" for stop, numbers in routes.items()]
    values["lines"] = "\n".join(lines) or "У радіусі пошуку Окіл не знайшов зупинок із прив’язаними маршрутами."

    active = [(key, round_final(home[key] or 0)) for key, weight in WEIGHTS.items() if weight]
    weakest = sorted(active, key=lambda item: item[1])[:3]
    values["weakest"] = ", ".join(f"«{CATEGORY_NAMES[key]}» — {score}/100" for key, score in weakest)
    missing = set(leisure_types) - nearest["home"].keys()
    if not leisure_types:
        values["missing_leisure"] = "У каталозі бракує даних для перевірки дозвілля."
    elif missing:
        labels = ", ".join(TYPE_NAMES.get(key, key) for key in sorted(missing))
        values["missing_leisure"] = f"Серед місць для дозвілля в зоні пошуку не знайдено таких типів — {labels}."
    else:
        values["missing_leisure"] = "Поблизу є всі типи місць для дозвілля з каталогу."

    neighbors = [
        calculate_overall_rating(cells[cell], WEIGHTS)
        for cell in h3.grid_ring(CELLS["home"], 1) if cell in cells
    ]
    if not neighbors:
        values["neighbors"] = "Для сусідніх ділянок оцінок у базі немає."
    elif max(neighbors) <= values["home_total"]:
        values["neighbors"] = f"Вищих оцінок поряд немає. Найкращий результат серед сусідів — {max(neighbors)}/100."
    else:
        gap = max(neighbors) - values["home_total"]
        values["neighbors"] = f"Найвищий бал серед сусідів — {max(neighbors)}/100. Перевага в балах — {gap}."

    # fetch_hexagons returns H3 order. Keep it as the tie breaker in both directions.
    ranked = [(row["h3_id"], round_final(row["study"])) for row in rows if row["study"] is not None]
    eligible = [(cell, score) for cell, score in ranked if score >= 70]
    for key, limit in (("top", 3), ("bottom", 2)):
        selected = sorted(eligible, key=lambda item: item[1], reverse=key == "top")[:limit]
        values[f"{key}_rows"] = selected
        values[key] = "\n".join(
            f"- [Відкрити ділянку](/?hex={cell}#map) — {score}/100" for cell, score in selected
        ) or "Ділянок, що відповідають цій умові, немає."
        if 0 < len(selected) < limit:
            values[key] += f"\nЗнайдено {len(selected)} із {limit} запитаних ділянок."
    return values


async def _load_reference_values(service):
    from sqlalchemy import select

    from app.ai_assistant import _mobility_scores, get_poi_information, get_transit_lines_information
    from app.hexagon_repository import fetch_hexagons
    from app.models import PointType

    async with service.session_factory() as db:
        rows = await fetch_hexagons(db)
        places = {
            key: (await get_poi_information(db, cell))["objects"]
            for key, cell in CELLS.items()
        }
        leisure = (await db.execute(select(PointType.type).where(PointType.category == "enjoyment"))).scalars().all()
        routes = await get_transit_lines_information(db, CELLS["other"])
    mobility = await _mobility_scores([CELLS["other"]], {"mobility": 1}, None)
    return _reference_values(rows, places, leisure, routes["routes_by_stop"], mobility.get(CELLS["other"]))


def _fill_references(cases, values):
    for case in cases:
        case["ideal_answer"] = case["ideal_answer"].format_map(values)
        if "scores" in case:
            case["expected_scores"] = {key: values[key] for key in case["scores"]}
        if "distances" in case:
            distances = values["distances"][case["expected_hex_id"]]
            case["expected_distances_m"] = {key: distances[key] for key in case["distances"] if key in distances}
        if "ranking" in case:
            case["expected_rows"] = values[case["ranking"] + "_rows"]


def _xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _write_bar_chart(path: Path, cases: list[dict[str, Any]], scores: list[float]) -> None:
    width, height = 1650, 720
    left, top, plot_width, plot_height = 72, 90, 1520, 480
    slot = plot_width / len(cases)
    colors = ["#2563eb", "#14b8a6", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4", "#84cc16", "#64748b"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="72" y="42" font-family="Segoe UI,Arial" font-size="25" font-weight="700" fill="#0f172a">Схожість відповіді ШІ з еталоном</text>',
        f'<text x="72" y="68" font-family="Segoe UI,Arial" font-size="14" fill="#475569">Косинусна схожість  · {len(cases)} запитів · вище означає ближче до еталонної відповіді</text>',
    ]
    zero_y = top + plot_height / 2
    for tick in range(-10, 11, 2):
        value = tick / 10
        y = top + plot_height * (1 - value) / 2
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#cbd5e1" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" font-family="Segoe UI,Arial" font-size="12" fill="#475569">{value:.1f}</text>')
    groups = [(name, len(list(items))) for name, items in groupby(cases, key=lambda case: case["group"])]
    group_colors = [colors[i % len(colors)] for i, (_, count) in enumerate(groups) for _ in range(count)]
    for i, (case, score) in enumerate(zip(cases, scores)):
        bar_w = slot * 0.68
        bar_h = max(1.0, plot_height / 2 * abs(score))
        x = left + i * slot + (slot - bar_w) / 2
        y = zero_y - bar_h if score >= 0 else zero_y
        color = group_colors[i]
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="3" fill="{color}"/>')
        label_y = y - 7 if score >= 0 else y + bar_h + 14
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{label_y:.1f}" text-anchor="middle" font-family="Segoe UI,Arial" font-size="11" fill="#0f172a">{score:.2f}</text>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + plot_height + 20}" text-anchor="middle" font-family="Segoe UI,Arial" font-size="11" fill="#334155">{case["id"]}</text>')
    group_y = top + plot_height + 48
    offset = 0
    for group, count in groups:
        center = left + (offset + count / 2) * slot
        offset += count
        parts.append(f'<text x="{center:.1f}" y="{group_y}" text-anchor="middle" font-family="Segoe UI,Arial" font-size="11" fill="#334155">{_xml(group)}</text>')
    parts.append('<text x="72" y="684" font-family="Segoe UI,Arial" font-size="12" fill="#64748b">Номер під стовпчиком відповідає запитанню в results.json. Схожість формулювань не підтверджує правильність фактів.</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_heatmap(path: Path, cases: list[dict[str, Any]], matrix: np.ndarray) -> None:
    cell, left, top = 36, 95, 110
    size = cell * len(cases)
    width, height = left + size + 95, top + size + 100
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="45" y="39" font-family="Segoe UI,Arial" font-size="23" font-weight="700" fill="#0f172a">Матриця схожості відповідей</text>',
        '<text x="45" y="66" font-family="Segoe UI,Arial" font-size="13" fill="#475569">Рядок — відповідь ШІ, стовпець — еталон. На діагоналі зіставлено відповіді на те саме запитання.</text>',
    ]
    for i, case in enumerate(cases):
        x = left + i * cell + cell / 2
        y = top + i * cell + cell / 2
        parts.append(f'<text x="{x:.1f}" y="{top - 10}" transform="rotate(-55 {x:.1f} {top - 10})" text-anchor="start" font-family="Segoe UI,Arial" font-size="10" fill="#334155">{case["id"]}</text>')
        parts.append(f'<text x="{left - 9}" y="{y + 3:.1f}" text-anchor="end" font-family="Segoe UI,Arial" font-size="10" fill="#334155">{case["id"]}</text>')
    for row in range(len(cases)):
        for col in range(len(cases)):
            value = float(matrix[row, col])
            clipped = min(1.0, max(-1.0, value))
            # Blue for low, pale neutral for midrange, green for high similarity.
            if clipped < 0.5:
                t = (clipped + 1.0) / 1.5
                rgb = (int(37 + (241 - 37) * t), int(99 + (245 - 99) * t), int(235 + (208 - 235) * t))
            else:
                t = (clipped - 0.5) / 0.5
                rgb = (int(241 + (16 - 241) * t), int(245 + (185 - 245) * t), int(208 + (129 - 208) * t))
            color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            x, y = left + col * cell, top + row * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
            if cell >= 25:
                text_color = "#ffffff" if clipped < 0.15 else "#0f172a"
                parts.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 3}" text-anchor="middle" font-family="Segoe UI,Arial" font-size="8" fill="{text_color}">{value:.2f}</text>')
    legend_y = top + size + 35
    for step in range(21):
        value = -1.0 + step / 10
        if value < 0.5:
            t = (value + 1.0) / 1.5
            rgb = (int(37 + (241 - 37) * t), int(99 + (245 - 99) * t), int(235 + (208 - 235) * t))
        else:
            t = (value - 0.5) / 0.5
            rgb = (int(241 + (16 - 241) * t), int(245 + (185 - 245) * t), int(208 + (129 - 208) * t))
        parts.append(f'<rect x="{left + step * 28}" y="{legend_y}" width="29" height="15" fill="#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"/>')
        if step % 4 == 0 or step == 20:
            parts.append(f'<text x="{left + step * 28 + 14}" y="{legend_y + 31}" text-anchor="middle" font-family="Segoe UI,Arial" font-size="10" fill="#475569">{value:.1f}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


async def _retry_provider_call(operation, label):
    for attempt in range(20):
        try:
            return await operation()
        except Exception as error:
            # The chat handler hides provider details from the user but Python
            # still keeps the original exception as context.
            original = error.__cause__ or error.__context__ or error
            message = str(original)
            provider_error = re.match(
                r"(Groq|Cloudflare embedding API) returned HTTP (\d{3})(?=[:.]|$)",
                message,
            )
            status = int(provider_error[2]) if provider_error else None
            if provider_error:
                reason = f"{provider_error[1]} HTTP {status}"
            elif message.startswith(("Groq connection failed.", "Cloudflare embedding API request failed.")):
                reason = "AI provider transport error"
            elif message.startswith(("Groq returned invalid JSON.", "Groq response must be",
                                     "Groq response has no", "Groq returned no")):
                reason = "invalid Groq response"
            else:
                reason = type(original).__name__

            transient = (
                status in {408, 429, 500, 502, 503, 504}
                or reason == "AI provider transport error"
                or isinstance(original, TimeoutError)
            )
            if not transient or attempt == 19:
                raise RuntimeError(f"{label} failed ({reason}).") from None

            hint = (
                re.search(r"try again in (?:(\d+)m\s*)?([0-9.]+)s", message, re.IGNORECASE)
                if status == 429 else None
            )
            delay = (
                60 * int(hint[1] or 0) + float(hint[2]) + 0.5
                if hint else min(60, 10 * 2 ** attempt)
            )
            print(f"{reason} during {label}. Retrying in {delay:.1f}s.", flush=True)
            await asyncio.sleep(delay)


def _chat_message(case):
    if not case["selected_hex_id"]:
        return case["question"]
    # The frontend puts map selection in a header. Only its H3 is trusted.
    return (
        f"Ділянка Львова (H3: {case['selected_hex_id']}). Оцінка комфорту: —. "
        f"Категорії: —.\n\n{case['question']}"
    )


def _check_reply(case, answer, state):
    from app.chat_dialogue import NEED_CELL
    from app.chat_service import NEED_COMPARISON_CELLS, UNRELATED_REPLY
    from app.intent_classifier import split_query

    predicted = state.get("activeIntent")
    unrelated = answer == UNRELATED_REPLY
    checks = {
        "intent": predicted == case["intent"],
        "reply_type": unrelated == (case["intent"] is None) and answer not in (NEED_CELL, NEED_COMPARISON_CELLS),
        "active_cell": state.get("activeHexId") == case["expected_hex_id"],
    }
    if "alias" in case:
        checks["saved_alias"] = (
            state.get("hexAlias") == case["alias"] and state.get("hexAliasId") == case["expected_hex_id"]
        )
    if "compare_to" in case:
        checks["comparison_cells"] = all(
            f"/?hex={cell}#map" in answer
            for cell in (case["expected_hex_id"], CELLS[case["compare_to"]])
        )
    if case.get("behavior") == "mixed":
        checks["supported_part_only"] = state.get("activeQuestion") == split_query(case["question"])[1]
    if case.get("behavior") == "no_hours":
        checks["no_invented_hours"] = "немає годин роботи" in answer and not re.search(r"\d{1,2}:\d{2}", answer)
    if case.get("expected_distances_m"):
        meters = re.findall(r"(?<!\w)(\d+)\s*м(?:етр\w*)?\b", answer.replace("**", ""), re.IGNORECASE)
        checks["distances_present"] = set(case["expected_distances_m"].values()) <= set(map(int, meters))
    if "expected_rows" in case:
        rows = re.findall(r"/\?hex=([0-9a-f]{15})#map\).*?(\d+)/100", answer)
        checks["ranked_cells_and_scores"] = [(cell, int(score)) for cell, score in rows] == case["expected_rows"]
        if not rows:
            checks["ranked_cells_and_scores"] &= "немає ділянок" in answer
    # This is a presence check only. It cannot tell which category a number describes.
    if case["intent"] == "weights_simulation":
        scores = re.findall(r"\b(\d+)/100\b", answer)
        checks["before_and_after"] = list(map(int, scores)) == list(case["expected_scores"].values())
    elif "expected_scores" in case:
        text = re.sub(r"\[[^\]]+\]\([^)]+\)", "", answer).replace("**", "")
        text = re.sub(r"(?<=\d)\s*(?:/|зі?\s+)\s*100\b", "", text)
        numbers = {int(n) for n in re.findall(r"(?<!\w)\d{1,3}(?!\w)", text)}
        checks["score_numbers_present"] = set(case["expected_scores"].values()) <= numbers
    return {
        "predicted_intent": predicted,
        "used_unrelated_reply": unrelated,
        "checks": checks,
        "behavior_passed": all(checks.values()),
    }


async def _collect_answers(cases, generate_reply, checkpoint_path, model):
    from app.chat_service import REPLY_TIMEOUT_SECONDS

    # Invalidate the whole conversation cache if the questions, reference
    # facts, selected cells, weights or model have changed.
    payload = json.dumps([model, cases], sort_keys=True, ensure_ascii=False)
    signature = hashlib.sha256(payload.encode()).hexdigest()
    checkpoint = {"signature": signature, "answers": {}}
    if checkpoint_path.exists():
        previous = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if previous.get("signature") == signature:
            checkpoint = previous

    histories = {}
    for case in cases:
        history = histories.setdefault(case["group"], [])
        message = _chat_message(case)
        saved = checkpoint["answers"].get(case["id"])
        if saved is None:
            async def ask():
                state = {}
                answer = await asyncio.wait_for(
                    generate_reply(message, history, state=state, user_weights=case["user_weights"]),
                    REPLY_TIMEOUT_SECONDS,
                )
                return {"ai_answer": answer, "state": state}

            saved = await _retry_provider_call(ask, f"chat reply for case {case['id']}")
            checkpoint["answers"][case["id"]] = saved
            temporary_path = checkpoint_path.with_suffix(".tmp")
            temporary_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary_path.replace(checkpoint_path)
            print(f"Completed answer {case['id']}/{len(cases)}", flush=True)
        else:
            print(f"Using saved answer {case['id']}/{len(cases)}", flush=True)

        answer, state = saved["ai_answer"], saved["state"]
        case.update(saved)
        case.update(_check_reply(case, answer, state))
        history.append({"requestId": case["id"], "question": message, "answer": answer, **state})


def _embedding_text(answer):
    # Exclude Markdown formatting and map URLs containing H3 identifiers.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", answer)
    return text.replace("**", "").strip()


async def run_benchmark(output_dir: Path) -> dict[str, Any]:
    import numpy as np

    from app.chat_service import _get_service, generate_reply
    from app.embedding_api import EMBEDDING_MODEL, create_embedder

    cases = make_cases()
    service = await _retry_provider_call(_get_service, "chat initialization")
    values = await _load_reference_values(service)
    _fill_references(cases, values)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / ".conversation_run_state.json"
    await _collect_answers(cases, generate_reply, checkpoint_path, service.client.model)

    embedder = create_embedder()
    texts = [_embedding_text(case[key]) for key in ("ai_answer", "ideal_answer") for case in cases]
    embeddings = await _retry_provider_call(lambda: embedder.embed_many(texts), "similarity scoring")
    vectors = np.asarray(embeddings, dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    matrix = vectors[:len(cases)] @ vectors[len(cases):].T
    scores = np.diag(matrix).tolist()
    for case, score in zip(cases, scores):
        case["similarity_to_ideal"] = score

    _write_bar_chart(output_dir / "similarity_by_query.svg", cases, scores)
    _write_heatmap(output_dir / "answer_similarity_matrix.svg", cases, matrix)
    result = {
        "hex_ids": CELLS,
        "answer_model": service.client.model,
        "answer_source": "app.chat_service.generate_reply",
        "reference_note": (
            "Еталони складено за даними перед запуском. Мобільність може змінитися між запитами. "
            "Схожість тексту й наявність чисел не гарантують правильності відповіді. "
            "Інтент визначено за станом діалогу після обробки запитання."
        ),
        "embedding_model": EMBEDDING_MODEL,
        "case_count": len(cases),
        "mean_similarity": float(np.mean(scores)),
        "intent_accuracy": float(np.mean([case["checks"]["intent"] for case in cases])),
        "failed_checks": {
            case["id"]: [name for name, passed in case["checks"].items() if not passed]
            for case in cases if not case["behavior_passed"]
        },
        "unrelated_behavior_passed": all(
            case["behavior_passed"] for case in cases if case.get("behavior") in {"unrelated", "mixed"}
        ),
        "cases": cases,
        "answer_to_ideal_similarity_matrix": matrix.tolist(),
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    checkpoint_path.unlink(missing_ok=True)
    return result


def _sample_data():
    rows = [
        {**dict.fromkeys(WEIGHTS, 70), "h3_id": cell, "study": study, "sport": 40}
        for cell, study in ((CELLS["home"], 90), (CELLS["other"], 80))
    ]
    places = {
        "home": [{"type": "pharmacy", "name": "Аптека біля вокзалу", "distance_m": 125}],
        "other": [{"type": "school", "name": "Ліцей", "distance_m": 200}],
    }
    return rows, places, ["park"], {"Вокзал": ["Т1", "А2"]}, None


def test_benchmark_covers_all_chat_intents_and_twenty_turns():
    from app.chat_sessions import MAX_SESSION_TURNS
    from app.intent_classifier import Intent, split_query

    cases = make_cases()
    assert len(cases) == len({case["question"] for case in cases}) == 20
    assert {case["intent"] for case in cases} == {None, *(intent.value for intent in Intent)}
    assert [case.get("behavior") for case in cases if case["intent"] is None] == ["unrelated"]
    for _, group in groupby(cases, key=lambda case: case["group"]):
        assert len(list(group)) <= MAX_SESSION_TURNS
    for case in cases:
        assert len(split_query(case["question"])) == (2 if case.get("behavior") == "mixed" else 1)
    values = _reference_values(*_sample_data())
    _fill_references(cases, values)
    assert all("{" not in case["ideal_answer"] and len(case["ideal_answer"]) > 100 for case in cases)
    assert "Аптека біля вокзалу" in cases[6]["ideal_answer"]
    assert "125 м" in cases[7]["ideal_answer"]
    assert "недоступний" in cases[13]["ideal_answer"]
    assert values["pair_total"] == 60
    assert values["top_rows"] == list(reversed(values["bottom_rows"]))


def test_benchmark_routes_real_dialogues_and_writes_reports(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock
    from xml.etree import ElementTree

    from app import ai_assistant, chat_service, embedding_api, hex_addresses, hexagon_repository
    from app.intent_classifier import ClassifiedQueryPart, Intent, IntentMatch, ParsedQuery, split_query
    from routers import hexagons

    cases = make_cases()
    # Supply raw predictions for the questions that need an embedding.
    # Aliases, ranks, filtering and follow-ups go through the actual adapter.
    raw = {
        part: case["intent"] for case in cases
        for part in split_query(case["question"])
    }
    raw[split_query(cases[-1]["question"])[0]] = None

    async def parse_query(question):
        ordered = tuple(
            ClassifiedQueryPart(part, IntentMatch(Intent(raw[part]) if raw[part] else None, 0.9, {}))
            for part in split_query(question)
        )
        return ParsedQuery(
            tuple(part for part in ordered if part.match.intent),
            tuple(part.text for part in ordered if part.match.intent is None),
            ordered,
        )

    rows, places, leisure, routes, _ = _sample_data()
    by_id = {row["h3_id"]: row for row in rows}
    pois = {CELLS[key]: items for key, items in places.items()}

    async def poi_info(db, cell):
        return {"h3_id": cell, "objects": pois[cell], "total_returned": len(pois[cell]), "truncated": False}

    monkeypatch.setattr(hexagon_repository, "fetch_hexagons", AsyncMock(return_value=rows))
    monkeypatch.setattr(hexagons, "fetch_hexagons", AsyncMock(return_value=rows))
    monkeypatch.setattr(ai_assistant, "fetch_hexagon", AsyncMock(side_effect=lambda db, cell: by_id[cell]))
    monkeypatch.setattr(ai_assistant, "fetch_hexagon_explanations", AsyncMock(return_value={}))
    monkeypatch.setattr(ai_assistant, "get_poi_information", poi_info)
    monkeypatch.setattr(ai_assistant, "get_transit_lines_information", AsyncMock(return_value={"routes_by_stop": routes}))
    monkeypatch.setattr(ai_assistant, "_mobility_scores", AsyncMock(return_value={}))
    monkeypatch.setattr(ai_assistant, "get_hex_addresses", AsyncMock(return_value={}))
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))

    @asynccontextmanager
    async def session():
        result = Mock()
        result.scalars.return_value.all.return_value = leisure
        yield SimpleNamespace(execute=AsyncMock(return_value=result))

    calls = []

    async def answer_intent(db, client, question, intent, cell, **options):
        calls.append((question, cell, options.get("comparison_h3_id"), len(options.get("history", ()))))
        if (
            intent in {Intent.WEIGHTS_SIMULATION, Intent.TOP_HEXAGONS}
            or ai_assistant.NEAREST_PHARMACY_HOURS.fullmatch(question)
            or (intent == Intent.COMPARE_HEXAGONS and "поясни" not in question)
        ):
            return await ai_assistant.answer_intent(db, client, question, intent, cell, **options)
        return "Відповідь без чисел для перевірки діагностики."

    service = chat_service.ChatAIService(
        SimpleNamespace(parse_query=parse_query), SimpleNamespace(model="offline"),
        answer_intent, session, Intent.PROJECT_INFO, Intent.HEX_SCORE,
    )
    monkeypatch.setattr(chat_service, "_service", service)
    embed_many = AsyncMock(return_value=[[1.0, 0.0]] * 20 + [[0.0, 1.0]] * 20)
    monkeypatch.setattr(embedding_api, "create_embedder", lambda: SimpleNamespace(embed_many=embed_many))

    report = asyncio.run(run_benchmark(tmp_path))
    assert report["intent_accuracy"] == 1
    assert len(calls) == 19
    assert calls[2][1:] == (CELLS["home"], None, 0)
    assert calls[3] == (calls[2][0], CELLS["other"], None, 1)
    assert calls[4][1:3] == calls[5][1:3] == (CELLS["other"], CELLS["home"])
    assert calls[6][3] == 0 and calls[7][1] == CELLS["home"]
    assert calls[17][0] == "Покажи 2 найгірших гексів за освітою з оцінкою щонайменше 70"
    assert calls[-1][0] == split_query(cases[-1]["question"])[1]
    for index in (5, 8, 12, 13, 17, 18, 19):
        assert report["cases"][index - 1]["behavior_passed"], report["failed_checks"]
    assert "score_numbers_present" in report["failed_checks"]["11"]
    assert "comparison_cells" in report["failed_checks"]["06"]
    assert report["mean_similarity"] == 0
    assert len(embed_many.await_args.args[0]) == 40
    assert len(json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["cases"]) == 20
    for chart in ("similarity_by_query.svg", "answer_similarity_matrix.svg"):
        ElementTree.parse(tmp_path / chart)
    assert not (tmp_path / ".conversation_run_state.json").exists()


def test_reply_checks_reject_wrong_numbers_and_reversed_results():
    cases = make_cases()
    _fill_references(cases, _reference_values(*_sample_data()))

    def checks(number, answer):
        case = cases[number - 1]
        state = {"activeIntent": case["intent"], "activeHexId": case["expected_hex_id"]}
        return _check_reply(case, answer, state)["checks"]

    assert not checks(7, "Найближча аптека за 1125 м.")["distances_present"]
    assert checks(7, "До аптеки **125 метрів**.")["distances_present"]
    cases[10]["expected_scores"] = {"home_total": 100}
    assert not checks(11, "Бал ділянки — 75/100.")["score_numbers_present"]
    assert checks(11, "Бал ділянки — 100 зі 100.")["score_numbers_present"]
    before, after = cases[11]["expected_scores"].values()
    assert not checks(12, f"{after}/100 → {before}/100")["before_and_after"]
    assert not checks(17, cases[17]["ideal_answer"])["ranked_cells_and_scores"]


def test_checkpoint_restores_turn_state_and_rejects_stale_questions(tmp_path):
    from unittest.mock import AsyncMock

    path = tmp_path / "state.json"
    cases = make_cases()[2:4]

    async def reply(message, history, *, state, user_weights):
        state.update(activeIntent="hex_overview", activeHexId=CELLS["home"], hexAlias="Дім")
        return "Огляд першої квартири."

    # Simulate interruption immediately after the first turn of a two-turn run.
    asyncio.run(_collect_answers(cases, reply, path, "model"))
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["answers"][cases[1]["id"]]
    path.write_text(json.dumps(saved), encoding="utf-8")

    resumed = AsyncMock(return_value="Друга квартира.")
    asyncio.run(_collect_answers(make_cases()[2:4], resumed, path, "model"))
    resumed.assert_awaited_once()
    assert resumed.await_args.args[1][0]["hexAlias"] == "Дім"
    assert resumed.await_args.args[1][0]["answer"] == "Огляд першої квартири."

    changed = make_cases()[2:4]
    changed[0]["question"] += " З іншими пріоритетами."
    asyncio.run(_collect_answers(changed, resumed, path, "model"))
    assert resumed.await_count == 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/ai_benchmark"),
        help="Directory for the JSON results and SVG charts.",
    )
    args = parser.parse_args()
    result = asyncio.run(run_benchmark(args.output))
    print(f"Completed {result['case_count']} cases; mean similarity: {result['mean_similarity']:.3f}")
    print(f"Chat intent accuracy: {result['intent_accuracy']:.1%}")
    print(f"Failed checks: {result['failed_checks']}")
    print(f"Charts and results: {args.output.resolve()}")
    if not result["unrelated_behavior_passed"]:
        raise SystemExit("One or more unrelated-request scenarios failed. See results.json.")


if __name__ == "__main__":
    main()
