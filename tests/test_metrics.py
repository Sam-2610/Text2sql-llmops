from llmops.evaluation.metrics import score_example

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
    r = score_example(CTX, "SELECT YEAR(a) FROM t", "SELECT a FROM t")
    assert r["skipped"] is True