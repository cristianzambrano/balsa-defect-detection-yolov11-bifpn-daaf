import json
import zipfile
from pathlib import Path

import pandas as pd

DIR = Path("repeated_seed_factorial")

SEEDS = [0, 21, 42, 84, 126]

VARIANTS = ["A0", "A1", "A2", "A3"]

ARCHITECTURE_NAMES = {
    "A0": "YOLOv11",
    "A1": "YOLOv11--BiFPN",
    "A2": "YOLOv11--DAAF",
    "A3": "YOLOv11--BiFPN--DAAF",
}

records = []

for variant in VARIANTS:

    for seed in SEEDS:

        run_dir = (
            DIR
            / variant
            / f"seed_{seed:03d}"
        )

        metadata_path = (
            run_dir
            / "run_metadata.json"
        )

        results_csv_path = (
            run_dir
            / "results.csv"
        )

        args_path = (
            run_dir
            / "args.yaml"
        )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Falta run_metadata.json:\n"
                f"{metadata_path}"
            )

        if not results_csv_path.is_file():
            raise FileNotFoundError(
                f"Falta results.csv:\n"
                f"{results_csv_path}"
            )

        if not args_path.is_file():
            raise FileNotFoundError(
                f"Falta args.yaml:\n"
                f"{args_path}"
            )

        with metadata_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        metrics = metadata["metrics"]
        model_information = metadata["model"]

        inference_ms = metrics.get(
            "validation_inference_ms",
            metrics.get(
                "inference_ms"
            )
        )

        records.append({
            "Variant": variant,

            "Architecture": metadata.get(
                "architecture",
                ARCHITECTURE_NAMES[variant]
            ),

            "Seed": int(
                metadata["seed"]
            ),

            "Precision": float(
                metrics["precision"]
            ),

            "Recall": float(
                metrics["recall"]
            ),

            "mAP@0.5": float(
                metrics["map50"]
            ),

            "mAP@0.5:0.95": float(
                metrics["map50_95"]
            ),

            "Time (ms/image)": float(
                inference_ms
            ),

            "Size (MB)": float(
                model_information[
                    "best_checkpoint_size_mb"
                ]
            )
        })


df_runs = pd.DataFrame(
    records
)

df_runs = df_runs.sort_values(
    by=[
        "Variant",
        "Seed"
    ]
).reset_index(
    drop=True
)




def mean_std_text(
    values,
    decimals=3
):

    mean_value = values.mean()
    std_value = values.std(ddof=1)

    return (
        f"{mean_value:.{decimals}f} "
        f"± {std_value:.{decimals}f}"
    )


table_rows = []
numeric_rows = []

for variant in VARIANTS:

    group = df_runs[
        df_runs["Variant"] == variant
    ]

    precision_mean = group[
        "Precision"
    ].mean()

    precision_std = group[
        "Precision"
    ].std(ddof=1)

    recall_mean = group[
        "Recall"
    ].mean()

    recall_std = group[
        "Recall"
    ].std(ddof=1)

    map50_mean = group[
        "mAP@0.5"
    ].mean()

    map50_std = group[
        "mAP@0.5"
    ].std(ddof=1)

    map5095_mean = group[
        "mAP@0.5:0.95"
    ].mean()

    map5095_std = group[
        "mAP@0.5:0.95"
    ].std(ddof=1)

    time_mean = group[
        "Time (ms/image)"
    ].mean()

    time_std = group[
        "Time (ms/image)"
    ].std(ddof=1)

    size_mean = group[
        "Size (MB)"
    ].mean()

    size_std = group[
        "Size (MB)"
    ].std(ddof=1)

    numeric_rows.append({
        "Variant": variant,
        "Architecture": ARCHITECTURE_NAMES[variant],

        "Precision_mean": precision_mean,
        "Precision_std": precision_std,

        "Recall_mean": recall_mean,
        "Recall_std": recall_std,

        "mAP50_mean": map50_mean,
        "mAP50_std": map50_std,

        "mAP50_95_mean": map5095_mean,
        "mAP50_95_std": map5095_std,

        "Time_mean": time_mean,
        "Time_std": time_std,

        "Size_mean": size_mean,
        "Size_std": size_std
    })

    table_rows.append({
        "Architecture": (
            f"{variant}: "
            f"{ARCHITECTURE_NAMES[variant]}"
        ),

        "Precision": mean_std_text(
            group["Precision"],
            decimals=3
        ),

        "Recall": mean_std_text(
            group["Recall"],
            decimals=3
        ),

        "mAP@0.5": mean_std_text(
            group["mAP@0.5"],
            decimals=3
        ),

        "mAP@0.5:0.95": mean_std_text(
            group["mAP@0.5:0.95"],
            decimals=3
        ),

        "Time (ms/image)": mean_std_text(
            group["Time (ms/image)"],
            decimals=1
        ),

        # En el paper el tamaño aparece únicamente como media.
        "Size (MB)": (
            f"{size_mean:.1f}"
        )
    })


df_numeric = pd.DataFrame(
    numeric_rows
).set_index(
    "Variant"
)

df_table = pd.DataFrame(
    table_rows
)




def relative_change(
    new_value,
    baseline_value
):
    return (
        (
            new_value
            - baseline_value
        )
        / baseline_value
        * 100.0
    )


baseline = df_numeric.loc[
    "A0"
]

improvement_rows = []

for variant in [
    "A1",
    "A2",
    "A3"
]:

    current = df_numeric.loc[
        variant
    ]

    map50_absolute = (
        current["mAP50_mean"]
        - baseline["mAP50_mean"]
    )

    map50_relative = relative_change(
        current["mAP50_mean"],
        baseline["mAP50_mean"]
    )

    map5095_absolute = (
        current["mAP50_95_mean"]
        - baseline["mAP50_95_mean"]
    )

    map5095_relative = relative_change(
        current["mAP50_95_mean"],
        baseline["mAP50_95_mean"]
    )

    time_increase = relative_change(
        current["Time_mean"],
        baseline["Time_mean"]
    )

    size_increase = relative_change(
        current["Size_mean"],
        baseline["Size_mean"]
    )

    improvement_rows.append({
        "Configuration": (
            f"{variant}–A0"
        ),

        "mAP@0.5 Absolute": (
            f"{map50_absolute:+.3f}"
        ),

        "mAP@0.5 Relative": (
            f"{map50_relative:+.2f}%"
        ),

        "mAP@0.5:0.95 Absolute": (
            f"{map5095_absolute:+.3f}"
        ),

        "mAP@0.5:0.95 Relative": (
            f"{map5095_relative:+.2f}%"
        ),

        "Time increase": (
            f"{time_increase:+.2f}%"
        ),

        "Size increase": (
            f"{size_increase:+.2f}%"
        )
    })


df_improvements = pd.DataFrame(
    improvement_rows
)


print(df_runs)

print(
    df_table.to_string(
        index=False
    )
)

print(
    df_improvements.to_string(
        index=False
    )
)