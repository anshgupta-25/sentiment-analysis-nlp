import pytest

from src import auth


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    auth.init_db(path, seed_demo=False)
    return path


def test_signup_and_login(db):
    u = auth.create_user("alice", "secret1", "Alice Smith", db_path=db)
    assert u["username"] == "alice" and u["full_name"] == "Alice Smith"
    assert auth.authenticate("alice", "secret1", db_path=db)["id"] == u["id"]
    assert auth.authenticate("ALICE", "secret1", db_path=db)["id"] == u["id"]  # case-insensitive


def test_wrong_password_and_unknown_user(db):
    auth.create_user("bob", "secret1", "Bob", db_path=db)
    with pytest.raises(auth.AuthError):
        auth.authenticate("bob", "wrong", db_path=db)
    with pytest.raises(auth.AuthError):
        auth.authenticate("nobody", "secret1", db_path=db)


def test_password_is_not_stored_in_plain_text(db):
    auth.create_user("carol", "secret1", "Carol", db_path=db)
    with auth.connect(db) as con:
        row = con.execute("SELECT * FROM users WHERE username='carol'").fetchone()
    assert "secret1" not in row["pw_hash"] and len(row["salt"]) == 32


@pytest.mark.parametrize("username,password,name", [
    ("ab", "secret1", "X"),            # username too short
    ("bad name", "secret1", "X"),      # space in username
    ("dave", "123", "X"),              # password too short
    ("dave", "secret1", "  "),         # empty name
])
def test_signup_validation(db, username, password, name):
    with pytest.raises(auth.AuthError):
        auth.create_user(username, password, name, db_path=db)


def test_duplicate_username(db):
    auth.create_user("erin", "secret1", "Erin", db_path=db)
    with pytest.raises(auth.AuthError, match="taken"):
        auth.create_user("Erin", "other12", "Erin 2", db_path=db)


def test_change_password(db):
    u = auth.create_user("frank", "secret1", "Frank", db_path=db)
    with pytest.raises(auth.AuthError):
        auth.change_password(u["id"], "wrong", "newpass1", db_path=db)
    auth.change_password(u["id"], "secret1", "newpass1", db_path=db)
    auth.authenticate("frank", "newpass1", db_path=db)
    with pytest.raises(auth.AuthError):
        auth.authenticate("frank", "secret1", db_path=db)


def test_history_is_per_user(db):
    a = auth.create_user("gina", "secret1", "Gina", db_path=db)
    b = auth.create_user("hank", "secret1", "Hank", db_path=db)
    auth.add_prediction(a["id"], "great film", "positive", 0.9, "Linear SVM", db_path=db)
    auth.add_prediction(a["id"], "awful film", "negative", 0.8, "Linear SVM", db_path=db)
    auth.add_prediction(b["id"], "fine", "positive", 0.6, "Naive Bayes", db_path=db)
    hist = auth.get_history(a["id"], db_path=db)
    assert [h["review"] for h in hist] == ["awful film", "great film"]  # newest first
    assert len(auth.get_history(b["id"], db_path=db)) == 1
    assert auth.clear_history(a["id"], db_path=db) == 2
    assert auth.get_history(a["id"], db_path=db) == []
    assert len(auth.get_history(b["id"], db_path=db)) == 1
