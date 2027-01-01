import pytest

from app.chat_dialogue import requested_nearby_types
from app.chat_service import checked_prompt_history
from app.park_names import chat_places, format_park_references, import_park_name, park_name


SHEVCHENKA = "Сквер (біля вул. Т. Шевченка, 386, 392, 402–406)"


@pytest.mark.parametrize(("source", "expected"), [
    ("Сквер (біля вул. Шевченка Т., 386; 392; 402; 403; 404; 405; 406)", SHEVCHENKA),
    ("Сквер (біля вул.\u00a0ШевченкаТ386;392;402;403;404;405;406)", SHEVCHENKA),
    ("Сквер (на вул. ВеличковськогоІ16а)", "Сквер (на вул. І. Величковського, 16а)"),
    ("Сквер (на вул. Величковського І., 16а)", "Сквер (на вул. І. Величковського, 16а)"),
    ("Сквер (вул. Франка І., 157б; 157а; 157)", "Сквер (вул. І. Франка, 157б, 157а, 157)"),
    ("Сквер (біля вул. Панча П., 10; 12)", "Сквер (біля вул. П. Панча, 10, 12)"),
    ("Сквер (на вул. Братів Міхновських, 40; 40а)", "Сквер (на вул. Братів Міхновських, 40, 40а)"),
    ("Сквер (вул. Пасічна, 1; 2; 3; 5/1; 6; 7; 8)", "Сквер (вул. Пасічна, 1–3, 5/1, 6–8)"),
    ("Сквер (на вул. Чупринки Т., ген., 5)", "Сквер (на вул. ген. Т. Чупринки, 5)"),
    ("Сквер (на вул. Коциловського Й. (між вул. Коциловського Й., 15 та в)", "Сквер (на вул. Й. Коциловського)"),
    ("Парк (вул. Липинського В. - вул. Лінкольна А.)", "Парк (вул. В. Липинського - вул. А. Лінкольна)"),
])
def test_park_labels_keep_distinct_buildings(source, expected):
    assert park_name(source) == expected
    assert park_name(expected) == expected


def test_restored_chat_keeps_distances_links_and_unrelated_numbers():
    suffix = " — 271 м\n[Інша адреса](/?hex=891e7689c8fffff#map) — 1;2;3"
    answer = "Сквер (біля вул. Шевченка Т386;392;402;403;404;405;406)" + suffix
    assert checked_prompt_history([{"answer": answer}])[0]["answer"] == SHEVCHENKA + suffix
    assert format_park_references("Стрийський парк, 1; 2; 3") == "Стрийський парк, 1; 2; 3"


def test_import_keeps_full_location_and_original_id(monkeypatch, tmp_path):
    from app.jobs import parse_parks

    loc = "між вул. Франка І., 157б; 157а; 157 та вул. Карманського П., 12"
    row = dict(name="Сквер", settlement="Львів", district="", location=loc, area="")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(parse_parks.pd, "read_excel", lambda _: parse_parks.pd.DataFrame([row]))
    monkeypatch.setattr(parse_parks, "geocode_park", lambda query, city: (49.84, 24.03))
    points, total, found = parse_parks.parse("parks.xls", strict_mappings=False)
    assert total == found == len(points) == 1
    assert points[0]["name"] == "Сквер (між вул. І. Франка, 157б, 157а, 157 та вул. П. Карманського, 12)"
    assert points[0]["external_id"] == "park_" + parse_parks._row_uid("Сквер", "Львів", "", loc, "") + "_0"
    assert parse_parks.extract_search_query("Сквер", "біля вул. Шевченка Т., 386; 392", "Львів") == (
        "вулиця Шевченка, 386, Львів"
    )


def test_long_labels_preserve_words_and_do_not_exceed_the_column():
    assert import_park_name("Стрийський парк", "вул. Прикладна") == "Стрийський парк"
    assert import_park_name("Сквер", "") == "Сквер"
    label = import_park_name("Сквер", "поблизу " + "будинку " * 40)
    assert len(label) <= 255 and label.endswith("будинку…)")


@pytest.mark.parametrize("question", ["Які тут парки?", "Покажи парки і сквери поруч", "Парки поблизу"])
def test_simple_park_queries_use_the_database_list(question):
    assert requested_nearby_types(question) == ("park",)


def test_sections_require_matching_names_and_positions():
    rows = [
        dict(type="park", name=name, park_external_id=f"park_{i:012x}_0", park_position=pos)
        for i, (name, pos) in enumerate([
            ("Сквер «Зелений» №1", b"a"),
            ('Сквер  "Зелений" № 2', b"a"),
            ("Сквер «Інший» №3", b"a"),
            ("Сквер «Зелений» №4", b"b"),
            ("Сквер «Зелений» №5", None),
            ("Сквер «Зелений» №6", None),
        ])
    ]
    assert [item["name"] for item in chat_places(rows)] == [
        "Сквер «Зелений»", "Сквер «Інший» №3", "Сквер «Зелений» №4",
        "Сквер «Зелений» №5", "Сквер «Зелений» №6",
    ]


def test_nearest_quoted_name_keeps_distinct_location_descriptions():
    rows = [
        dict(type="park", name=name, park_external_id=f"park_{i:012x}_0",
             park_position=bytes([i]), distance_m=distance)
        for i, (name, distance) in enumerate([
            ('Парк (на вул. Замарстинівській у житловому районі "Під Голоском"…)', 796),
            ('Парк "Під Голоском"', 1097),
            ('Парк у житловому районі "Під Голоском"', 1195),
            ('Парк у житловому районі "Під Голоском”', 1287),
            ('Парк  у житловому районі «Під Голоском»', 1300),
            ('Сквер у житловому районі «Під Голоском»', 1320),
        ])
    ]
    assert [item["distance_m"] for item in chat_places(rows)] == [796, 1097, 1195, 1320]


def test_park_identity_keeps_importer_collision_suffix_and_neighbor_area():
    rows = [
        dict(type="park", name="Парк", park_external_id="park_99eebb5551dc_" + suffix, h3_id=area)
        for suffix, area in [("0", "a"), ("1", "a"), ("2_0", "a"), ("2_1", "a"), ("3", "b")]
    ]
    assert [item["h3_id"] for item in chat_places(rows)] == ["a", "a", "b"]
