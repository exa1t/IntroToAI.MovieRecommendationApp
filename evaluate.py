"""Offline evaluation.   OWNER: Huy        Run:  python evaluate.py

Protocol: split_by_user -> build features/popularity on TRAIN only ->
for a sample of users (e.g. 100, fixed seed) get top-k from:
  1. popularity only (baseline)   2. tree only (alpha=1)   3. hybrid (alpha=0.7)
A hit = a test movie the user rated >= 4. Report Precision@10 and Recall@10
averaged over users, as a table (this goes in the report and slide 8).
"""


def precision_recall_at_k(recommended: list[int], relevant: set[int], k: int = 10
                          ) -> tuple[float, float]:
    raise NotImplementedError("TODO(Huy)")


def main() -> None:
    raise NotImplementedError("TODO(Huy)")


if __name__ == "__main__":
    main()
