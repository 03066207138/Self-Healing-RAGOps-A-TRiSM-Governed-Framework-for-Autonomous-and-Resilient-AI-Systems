import csv
import os
from typing import Dict, Any


class MetricsLogger:
    def __init__(self, path: str = "metrics_log.csv"):
        self.path = path

        self.fieldnames = [
            "request_id",
            "latency_ms",
            "retrieved_doc_ids",
            "governance_score",
            "coverage_at_k",
            "faithfulness",
            "hallucination_rate",
            "recovery_efficiency",
            "reward",
            "autonomy_score",
            "anomaly_detected",
            "anomaly_type",
            "healing_action",
            "status_after_heal",
        ]

        self._ensure_header()

    def _ensure_header(self):
        """Write header if file does not exist or is empty."""
        if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
            print("📁 Creating new CSV file:", os.path.abspath(self.path))
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=self.fieldnames,
                    quoting=csv.QUOTE_ALL
                )
                writer.writeheader()

    @staticmethod
    def _sanitize(v: Any) -> Any:
        """
        Prevent CSV corruption:
        - Convert datetime to ISO string
        - Convert lists/tuples to pipe-separated string
        - Replace newlines in strings
        """
        if hasattr(v, "isoformat"):
            return v.isoformat()

        if isinstance(v, (list, tuple)):
            return "|".join(str(x) for x in v)

        if isinstance(v, str):
            return v.replace("\r\n", " ").replace("\n", " ").strip()

        return v

    def log(self, row: Dict[str, Any]):
        """Log a single metrics row with debug."""
        out = {}

        for k in self.fieldnames:
            v = row.get(k, "")
            out[k] = self._sanitize(v)

        if isinstance(out.get("retrieved_doc_ids", ""), str):
            out["retrieved_doc_ids"] = out["retrieved_doc_ids"].replace(",", "|")

        # 🔍 Debug prints
        print("\n========== CSV LOG DEBUG ==========")
        print("📂 File path:", os.path.abspath(self.path))
        print("🆔 Request ID:", out.get("request_id"))
        print("🧾 Row data:", out)
        print("==================================\n")

        try:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=self.fieldnames,
                    quoting=csv.QUOTE_ALL
                )
                writer.writerow(out)

                # 🔥 Force write to disk
                f.flush()
                os.fsync(f.fileno())

            print("✅ Row successfully written to CSV\n")

        except Exception as e:
            print("❌ CSV WRITE ERROR:", str(e))

    def summary(self) -> Dict[str, float]:
        """Compute averages for key numeric metrics from CSV."""
        if not os.path.exists(self.path):
            return {}

        import pandas as pd

        df = pd.read_csv(self.path, engine="python", on_bad_lines="skip")

        if df.empty:
            return {}

        df.columns = [c.lower().strip() for c in df.columns]

        numeric_cols = [
            "latency_ms",
            "coverage_at_k",
            "faithfulness",
            "hallucination_rate",
            "recovery_efficiency",
            "governance_score",
            "autonomy_score",
            "reward",
        ]

        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        def safe_mean(col):
            return round(df[col].mean(), 3) if col in df.columns else 0.0

        return {
            "Avg Latency (ms)": safe_mean("latency_ms"),
            "Avg Coverage@K": safe_mean("coverage_at_k"),
            "Avg Faithfulness": safe_mean("faithfulness"),
            "Avg Hallucination": safe_mean("hallucination_rate"),
            "Avg Recovery Efficiency": safe_mean("recovery_efficiency"),
            "Avg Governance Score": safe_mean("governance_score"),
            "Avg Autonomy Score": safe_mean("autonomy_score"),
            "Avg Reward (RL)": safe_mean("reward"),
        }