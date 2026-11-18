def test_wildcard_import_exposes_only_user_facing_dataset_api():
    namespace = {}
    exec("from mpds import *", namespace)
    assert {name for name in namespace if not name.startswith("_")} == {
        "Dataset", "DatasetSpec", "CreateOptions", "OpenOptions",
        "ColumnCreateOptions", "ColumnOpenOptions",
    }
