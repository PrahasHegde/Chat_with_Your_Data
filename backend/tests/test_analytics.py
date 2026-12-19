import pytest

from app.errors import LLMError
from tests.test_chat import events
from tests.test_tables import workbook

HEADER = ["Order ID", "Date", "Region", "Product", "Units", "Revenue"]
ROWS = [
    [1001, "2025-01-05", "North", "Tent", 2, 400.0],
    [1002, "2025-02-11", "North", "Stove", 1, 90.5],
    [1003, "2025-03-02", "South", "Tent", 3, 600.0],
    [1004, "2025-03-20", "South", "Stove", None, 85.0],
    [1004, "2025-03-20", "South", "Stove", None, 85.0],
]
CSV = "\n".join(",".join("" if v is None else str(v) for v in row) for row in [HEADER, *ROWS])


@pytest.fixture
def url(client, upload):
    return f"/api/documents/{upload('orders.csv', CSV.encode())['id']}"


def analyse(client, url, **body):
    response = client.post(f"{url}/analysis", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def points(series):
    return {p["label"]: p["value"] for p in series["points"]}


def test_dashboard_is_chosen_from_the_data(client, url):
    result = analyse(client, url)
    assert (result["measure"], result["aggregate"]) == ("Revenue", "sum")
    assert result["measures"] == ["Units", "Revenue"]  # not the order number
    assert (result["row_count"], result["duplicates"]) == (5, 1)
    assert points({"points": result["tiles"]})["Total"] == 1260.5
    region, product = result["breakdowns"]
    assert (region["name"], points(region)) == ("Region", {"South": 770, "North": 490.5})
    assert points(product) == {"Tent": 1000, "Stove": 260.5}
    assert (result["trend"]["grain"], len(result["trend"]["points"])) == ("month", 3)
    units = next(c for c in result["columns"] if c["name"] == "Units")
    assert (units["missing"], units["lowest"], units["highest"]) == (2, 1, 3)


def test_selection_and_filters(client, url):
    result = analyse(client, url, measure="Units", aggregate="average", filters={"Region": "North"})
    assert (result["row_count"], result["total_rows"]) == (2, 5)
    assert [(b["name"], points(b)) for b in result["breakdowns"]] == [
        ("Product", {"Tent": 2, "Stove": 1})
    ]
    assert result["trend"] is None  # two months are not a trend
    nothing = analyse(client, url, filters={"Region": "x' OR 1=1 --"})
    assert nothing["row_count"] == 0


def test_names_from_the_request_are_checked(client, url, upload):
    for body in ({"measure": "Order ID"}, {"filters": {'x" = 1 --': "1"}}, {"measure": "1; DROP"}):
        assert client.post(f"{url}/analysis", json=body).status_code == 400
    assert client.post(f"{url}/analysis", json={"table": "nope"}).status_code == 404
    assert client.post(f"{url}/analysis", json={"aggregate": "nope"}).status_code == 422
    text = upload()["id"]
    assert client.post(f"/api/documents/{text}/analysis", json={}).status_code == 404


def test_tables_without_figures_or_rows_to_group(client, upload):
    content = workbook(Staff=[["Name", "Team"], ["Ana", "A"], ["Bo", "B"], ["Cy", "A"]])
    result = analyse(client, f"/api/documents/{upload('staff.xlsx', content)['id']}")
    assert (result["measure"], result["aggregate"], result["trend"]) == (None, "count", None)
    assert result["tiles"] == [{"label": "Rows", "value": 3}]
    assert points(result["breakdowns"][1]) == {"A": 2, "B": 1}


def test_insights_are_written_from_computed_figures(client, url, llm):
    llm.reply = ["South ", "leads."]
    result = events(client.post(f"{url}/insights", json={"model": "small"}))
    assert result == [("token", "South "), ("token", "leads."), ("end", None)]
    [(messages, model)] = llm.calls
    assert model == "small"
    facts = messages[-1].content
    assert "sum of Revenue by Region: South: 770.00 (61%); North: 490.50 (39%)" in facts
    assert "average of Revenue by Region: North: 245.25; South: 256.67" not in facts
    assert "average of Revenue by Region: South: 256.67; North: 245.25" in facts
    assert "Empty cells: Units (2)" in facts

    llm.error = LLMError("Rate limited")
    assert events(client.post(f"{url}/insights", json={}))[-1] == ("error", "Rate limited")
    assert client.post(f"{url}/insights", json={"model": "nope"}).status_code == 400
