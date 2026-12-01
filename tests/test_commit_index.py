from memo_sleep.data.commit_index import change_operations, current_and_history


def test_rename_normalizes_both_paths_and_keeps_scope():
    assert change_operations(
        [
            {"status": "R", "old_path": "src/oss/langgraph/old.md", "path": "src/oss/langgraph/new.mdx"},
            {"status": "R", "old_path": "src/oss/langgraph/remove.mdx", "path": "other/moved.mdx"},
            {"status": "R", "old_path": "other/in.md", "path": "src/oss/langgraph/add.md"},
            {"status": "M", "path": "src/oss/langgraph/change.md"},
            {"status": "M", "path": "src/oss/langgraph/picture.png"},
        ]
    ) == [("D", "old.md"), ("A", "new.mdx"), ("D", "remove.mdx"), ("A", "add.md"), ("M", "change.md")]


def test_history_hits_cannot_displace_current_snapshot():
    metadata = {"kind": "commit_subject"}
    diff = {"kind": "signed_hunk", "source_id": "best-diff"}
    second_diff = {"kind": "signed_hunk", "source_id": "other-diff"}
    current = {"kind": "snapshot", "source_id": "current-file"}
    assert current_and_history([metadata, diff, second_diff, current]) == [current, diff]
    assert current_and_history([metadata, current]) == [current]
