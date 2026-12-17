from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.retention_analysis import make_snapshot, read_transactions, write_transactions


class RetentionAnalysisTests(unittest.TestCase):
    def test_cleaning_removes_returns_invalid_rows_and_missing_customers(self):
        raw = pd.DataFrame(
            [
                ["1001", "A", "2021-01-01", 2, 5.0, "UK", 1],
                ["C1002", "A", "2021-01-02", 1, 5.0, "UK", 1],
                ["1003", "A", "2021-01-03", -1, 5.0, "UK", 1],
                ["1004", "A", "2021-01-04", 1, 0.0, "UK", 1],
                ["1005", "A", "2021-01-05", 1, 5.0, "UK", None],
            ],
            columns=[
                "Invoice",
                "StockCode",
                "InvoiceDate",
                "Quantity",
                "Price",
                "Country",
                "Customer ID",
            ],
        )
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "mock.xlsx"
            input_path.touch()
            with patch("pandas.read_excel", return_value=raw):
                cleaned = read_transactions(input_path)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["revenue"], 10.0)

    def test_sql_snapshot_uses_only_past_features_and_forward_target(self):
        transactions = pd.DataFrame(
            [
                ["1", "A1", "2021-01-01 10:00:00", 2, 10.0, "UK"],
                ["1", "A2", "2021-01-20 10:00:00", 1, 7.0, "UK"],
                ["1", "A3", "2021-02-10 10:00:00", 1, 9.0, "UK"],
                ["2", "B1", "2021-01-15 10:00:00", 3, 5.0, "France"],
            ],
            columns=[
                "customer_id",
                "invoice",
                "invoice_date",
                "quantity",
                "revenue",
                "country",
            ],
        )
        transactions["invoice_date"] = pd.to_datetime(transactions["invoice_date"])
        connection = sqlite3.connect(":memory:")
        try:
            write_transactions(connection, transactions)
            snapshot = make_snapshot(connection, pd.Timestamp("2021-02-01"))
        finally:
            connection.close()

        by_customer = snapshot.set_index("customer_id")
        self.assertEqual(int(by_customer.loc["1", "frequency"]), 2)
        self.assertEqual(float(by_customer.loc["1", "monetary"]), 17.0)
        self.assertEqual(int(by_customer.loc["1", "non_repeat"]), 0)
        self.assertEqual(int(by_customer.loc["2", "non_repeat"]), 1)
        self.assertEqual(int(by_customer.loc["2", "recency"]), 17)


if __name__ == "__main__":
    unittest.main()
