from llmops.evaluation.metrics import extract_sql, score_example

CTX = "CREATE TABLE t(a INT); INSERT INTO t VALUES (1),(2),(3);"


def test_correct_query():
    r = score_example(CTX, "SELECT a FROM t WHERE a>1", "SELECT a FROM t WHERE a > 1")
    assert r == {"skipped": False, "valid": True, "correct": True}


def test_wrong_but_valid():
    r = score_example(CTX, "SELECT a FROM t WHERE a>1", "SELECT a FROM t")
    assert r == {"skipped": False, "valid": True, "correct": False}


def test_invalid_prediction():
    r = score_example(CTX, "SELECT a FROM t", "SELEC a FROM")
    assert r == {"skipped": False, "valid": False, "correct": False}


def test_unrunnable_reference_is_skipped():
    assert score_example(CTX, "SELECT YEAR(a) FROM t", "SELECT a FROM t")["skipped"] is True


def test_order_matters_only_with_order_by():
    assert score_example(CTX, "SELECT a FROM t ORDER BY a ASC",
                         "SELECT a FROM t ORDER BY a DESC")["correct"] is False
    assert score_example(CTX, "SELECT a FROM t",
                         "SELECT a FROM t ORDER BY a DESC")["correct"] is True


def test_float_rounding():
    assert score_example("", "SELECT 1.0/3", "SELECT 0.33333")["correct"] is True


def test_extract_sql_handles_fences_and_chatter():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Sure! Here it is: SELECT a FROM t; hope that helps") == "SELECT a FROM t"