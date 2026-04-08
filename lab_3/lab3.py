import csv
import json
import math
from itertools import combinations
from pathlib import Path

import cv2 # type: ignore
import numpy as np # type: ignore
from mysql.connector import Error # type: ignore

from fingerprint_pipeline import BASE_DIR, db_connect, ensure_table_exists


MATCHING_THRESHOLDS = [5, 10, 15, 20, 25]
DECISION_THRESHOLDS = [round(index / 20, 2) for index in range(0, 21)]
MATCHING_REPORT = BASE_DIR / "matching_scores.csv"
METRICS_REPORT = BASE_DIR / "threshold_metrics.csv"
TRADEOFF_IMAGE = BASE_DIR / "threshold_tradeoff.png"


def fetch_templates():
    ensure_table_exists()
    conn = db_connect()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT FingerprintID, SubjectID, ImagePath, Template, MinutiaeCount
            FROM fingerprints
            ORDER BY SubjectID, FingerprintID
            """
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    return [
        {
            "fingerprint_id": row["FingerprintID"],
            "subject_id": row["SubjectID"],
            "image_path": row["ImagePath"],
            "template": json.loads(row["Template"]),
            "minutiae_count": row["MinutiaeCount"],
        }
        for row in rows
    ]


def match_templates(template_a, template_b, distance_threshold):
    if not template_a or not template_b:
        return 0.0, 0

    matched_indices = set()
    matches = 0

    for minutia_a in template_a:
        best_index = None
        best_distance = None

        for index, minutia_b in enumerate(template_b):
            if index in matched_indices:
                continue
            if minutia_a["type"] != minutia_b["type"]:
                continue

            distance = math.hypot(
                minutia_a["x"] - minutia_b["x"],
                minutia_a["y"] - minutia_b["y"],
            )
            if distance > distance_threshold:
                continue

            if best_distance is None or distance < best_distance:
                best_index = index
                best_distance = distance

        if best_index is not None:
            matched_indices.add(best_index)
            matches += 1

    score = (2 * matches) / (len(template_a) + len(template_b))
    return score, matches


def build_pairs(records):
    genuine_pairs = []
    impostor_pairs = []

    for left, right in combinations(records, 2):
        if left["subject_id"] == right["subject_id"]:
            genuine_pairs.append((left, right))
        else:
            impostor_pairs.append((left, right))

    used_self_pairs = False
    if not genuine_pairs:
        genuine_pairs = [(record, record) for record in records]
        used_self_pairs = True

    return genuine_pairs, impostor_pairs, used_self_pairs


def evaluate_thresholds(records, matching_thresholds=MATCHING_THRESHOLDS):
    genuine_pairs, impostor_pairs, used_self_pairs = build_pairs(records)
    score_rows = []
    metrics_rows = []

    for distance_threshold in matching_thresholds:
        genuine_scores = []
        impostor_scores = []

        for probe, candidate in genuine_pairs:
            score, matches = match_templates(
                probe["template"],
                candidate["template"],
                distance_threshold,
            )
            genuine_scores.append(score)
            score_rows.append(
                {
                    "distance_threshold": distance_threshold,
                    "probe_id": probe["fingerprint_id"],
                    "candidate_id": candidate["fingerprint_id"],
                    "same_subject": 1,
                    "matches": matches,
                    "score": round(score, 4),
                }
            )

        for probe, candidate in impostor_pairs:
            score, matches = match_templates(
                probe["template"],
                candidate["template"],
                distance_threshold,
            )
            impostor_scores.append(score)
            score_rows.append(
                {
                    "distance_threshold": distance_threshold,
                    "probe_id": probe["fingerprint_id"],
                    "candidate_id": candidate["fingerprint_id"],
                    "same_subject": 0,
                    "matches": matches,
                    "score": round(score, 4),
                }
            )

        best_result = None
        for decision_threshold in DECISION_THRESHOLDS:
            false_accepts = sum(score >= decision_threshold for score in impostor_scores)
            false_rejects = sum(score < decision_threshold for score in genuine_scores)

            far = false_accepts / len(impostor_scores) if impostor_scores else 0.0
            frr = false_rejects / len(genuine_scores) if genuine_scores else 0.0
            err = (far + frr) / 2

            current = {
                "distance_threshold": distance_threshold,
                "decision_threshold": decision_threshold,
                "FAR": far,
                "FRR": frr,
                "ERR": err,
                "genuine_pairs": len(genuine_scores),
                "impostor_pairs": len(impostor_scores),
                "genuine_mode": "self-comparison" if used_self_pairs else "same-subject",
            }

            if best_result is None:
                best_result = current
                continue

            best_gap = abs(best_result["FAR"] - best_result["FRR"])
            current_gap = abs(current["FAR"] - current["FRR"])

            if (current_gap, current["ERR"]) < (best_gap, best_result["ERR"]):
                best_result = current

        metrics_rows.append(best_result)

    return score_rows, metrics_rows


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_point(x_value, y_value, plot_left, plot_top, plot_width, plot_height):
    x_coord = int(plot_left + x_value * plot_width)
    y_coord = int(plot_top + plot_height - (y_value * plot_height))
    return x_coord, y_coord


def create_tradeoff_image(metrics_rows, output_path=TRADEOFF_IMAGE):
    width = 1200
    height = 720
    margin_left = 110
    margin_right = 70
    margin_top = 80
    margin_bottom = 110
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    colors = {
        "FAR": (40, 90, 220),
        "FRR": (60, 170, 60),
        "ERR": (220, 130, 40),
    }

    cv2.rectangle(
        canvas,
        (margin_left, margin_top),
        (margin_left + plot_width, margin_top + plot_height),
        (230, 230, 230),
        -1,
    )

    for tick in range(0, 11):
        y_value = tick / 10
        y = int(margin_top + plot_height - (y_value * plot_height))
        cv2.line(canvas, (margin_left, y), (margin_left + plot_width, y), (210, 210, 210), 1)
        cv2.putText(
            canvas,
            f"{y_value:.1f}",
            (35, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    min_distance = min(row["distance_threshold"] for row in metrics_rows)
    max_distance = max(row["distance_threshold"] for row in metrics_rows)
    distance_span = max(max_distance - min_distance, 1)

    for row in metrics_rows:
        x_ratio = (row["distance_threshold"] - min_distance) / distance_span
        x = int(margin_left + x_ratio * plot_width)
        cv2.line(canvas, (x, margin_top), (x, margin_top + plot_height), (225, 225, 225), 1)
        cv2.putText(
            canvas,
            str(row["distance_threshold"]),
            (x - 12, margin_top + plot_height + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    cv2.line(
        canvas,
        (margin_left, margin_top + plot_height),
        (margin_left + plot_width, margin_top + plot_height),
        (60, 60, 60),
        2,
    )
    cv2.line(
        canvas,
        (margin_left, margin_top),
        (margin_left, margin_top + plot_height),
        (60, 60, 60),
        2,
    )

    series_names = ["FAR", "FRR", "ERR"]
    for series_name in series_names:
        points = []
        for row in metrics_rows:
            x_ratio = (row["distance_threshold"] - min_distance) / distance_span
            points.append(
                _plot_point(
                    x_ratio,
                    row[series_name],
                    margin_left,
                    margin_top,
                    plot_width,
                    plot_height,
                )
            )

        for start, end in zip(points, points[1:]):
            cv2.line(canvas, start, end, colors[series_name], 3)
        for point in points:
            cv2.circle(canvas, point, 6, colors[series_name], -1)

    best_row = min(metrics_rows, key=lambda row: (row["ERR"], abs(row["FAR"] - row["FRR"])))
    best_x_ratio = (best_row["distance_threshold"] - min_distance) / distance_span
    best_point = _plot_point(
        best_x_ratio,
        best_row["ERR"],
        margin_left,
        margin_top,
        plot_width,
        plot_height,
    )
    cv2.circle(canvas, best_point, 10, (20, 20, 20), 2)
    cv2.putText(
        canvas,
        (
            f"Optimal: d={best_row['distance_threshold']}, t={best_row['decision_threshold']:.2f}, "
            f"ERR={best_row['ERR']:.3f}"
        ),
        (margin_left + 20, margin_top + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        "Fingerprint Threshold Tradeoff",
        (margin_left, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Distance threshold",
        (margin_left + (plot_width // 2) - 80, height - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Rate",
        (25, margin_top - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )

    legend_x = width - 240
    legend_y = 95
    for index, series_name in enumerate(series_names):
        y = legend_y + (index * 35)
        cv2.line(canvas, (legend_x, y), (legend_x + 45, y), colors[series_name], 3)
        cv2.circle(canvas, (legend_x + 22, y), 5, colors[series_name], -1)
        cv2.putText(
            canvas,
            series_name,
            (legend_x + 60, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output_path), canvas)


def print_metrics(metrics_rows):
    print("Distance | Decision | FAR | FRR | ERR")
    print("---------------------------------------")
    for row in metrics_rows:
        print(
            f"{row['distance_threshold']:>8} | {row['decision_threshold']:>8.2f} "
            f"| {row['FAR']:.3f} | {row['FRR']:.3f} | {row['ERR']:.3f}"
        )

    best_overall = min(
        metrics_rows,
        key=lambda row: (row["ERR"], abs(row["FAR"] - row["FRR"])),
    )
    print("\nOptimal configuration")
    print(
        f"Distance threshold: {best_overall['distance_threshold']} pixels, "
        f"decision threshold: {best_overall['decision_threshold']:.2f}, "
        f"FAR: {best_overall['FAR']:.3f}, "
        f"FRR: {best_overall['FRR']:.3f}, "
        f"ERR: {best_overall['ERR']:.3f}"
    )
    print(f"Genuine comparison mode: {best_overall['genuine_mode']}")


def main():
    records = fetch_templates()
    if len(records) < 2:
        raise ValueError(
            "At least two stored fingerprints are required before running matching. "
            "Run fingerprint_pipeline.py first."
        )

    score_rows, metrics_rows = evaluate_thresholds(records)

    write_csv(
        MATCHING_REPORT,
        score_rows,
        ["distance_threshold", "probe_id", "candidate_id", "same_subject", "matches", "score"],
    )
    write_csv(
        METRICS_REPORT,
        metrics_rows,
        [
            "distance_threshold",
            "decision_threshold",
            "FAR",
            "FRR",
            "ERR",
            "genuine_pairs",
            "impostor_pairs",
            "genuine_mode",
        ],
    )
    create_tradeoff_image(metrics_rows)

    print(f"Total stored templates: {len(records)}")
    print_metrics(metrics_rows)
    print(f"\nMatching report saved to: {MATCHING_REPORT}")
    print(f"Metrics report saved to: {METRICS_REPORT}")
    print(f"Tradeoff image saved to: {TRADEOFF_IMAGE}")


if __name__ == "__main__":
    try:
        main()
    except Error as exc:
        print(f"Database error: {exc}")
    except Exception as exc:
        print(f"Evaluation failed: {exc}")
