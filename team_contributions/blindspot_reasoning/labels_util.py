"""labels_util.py -- read the label columns straight from the CSV so every script works
with ANY label set (synthetic 6-label data OR the real Therapist Q&A labels)."""
META_COLS = {"text", "source", "split", "domain", "templates", "n_labels"}


def get_labels(df):
    return [c for c in df.columns if c not in META_COLS]
