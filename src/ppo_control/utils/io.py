"""実験ログ・生データ（JSON / CSV）の保存および読み込みユーティリティ.

Sandve+ (2013) のルール5（中間結果の標準形式保存）およびルール7（プロット用生データ保存）
に従い、実験メトリクスや評価結果を汎用的な JSON / CSV 形式で永続化する。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def save_json(data: Any, path: str | Path) -> Path:
    """データを整形済みJSONファイルとして保存する.

    Args:
        data: JSONシリアライズ可能なオブジェクト。
        path: 出力先パス。

    Returns:
        保存したファイルの Path。
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    return out_path


def load_json(path: str | Path) -> Any:
    """JSONファイルを読み込む.

    Args:
        path: 読み込むJSONファイルのパス。

    Returns:
        パースされたPythonオブジェクト。
    """
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def save_metrics_csv(records: list[dict[str, Any]], path: str | Path) -> Path:
    """メトリクス履歴をCSVファイルとして保存する.

    Args:
        records: 1イテレーションごとのメトリクス辞書のリスト。
        path: 出力先CSVファイルのパス。

    Returns:
        保存したファイルの Path。

    Raises:
        ValueError: records が空の場合。
    """
    if not records:
        raise ValueError("保存するメトリクスレコードが空です")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 全レコードに出現するキーを順序を保って収集
    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)

    with out_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return out_path


def load_metrics_csv(path: str | Path) -> list[dict[str, float]]:
    """CSVファイルから数値メトリクス履歴を読み込む.

    Args:
        path: 読み込むCSVファイルのパス。

    Returns:
        各行を ``{列名: float値}`` とした辞書のリスト。
    """
    in_path = Path(path)
    rows: list[dict[str, float]] = []
    with in_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            parsed: dict[str, float] = {}
            for key, value in row.items():
                if value is None or value == "":
                    continue
                parsed[key] = float(value)
            rows.append(parsed)
    return rows
