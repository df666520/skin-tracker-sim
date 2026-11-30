"""Shared CSV format for individual runs and streamed comparison runs."""
from scipy.spatial.transform import Rotation


def trace_fields():
    fields=["time_s","distance_m","actual_position_error_mm","actual_rotation_error_deg",
            "baseline_position_error_mm","baseline_rotation_error_deg","measured_position_error_mm","measured_rotation_error_deg"]
    fields += [f"{prefix}_A{i+1}_deg" for prefix in ("command","nominal") for i in range(6)]
    fields += [f"{prefix}_{axis}" for prefix in ("desired","actual","measured")
               for axis in ("x_m","y_m","z_m","qx","qy","qz","qw")]
    return fields


def trace_row(record):
    row=[record["time_s"],record["distance_m"],*record["errors"],*record["measured_errors"],*record["q"],*record["q_ref"]]
    for key in ("desired","actual","measured"):
        row.extend([*record[key][:3,3],*Rotation.from_matrix(record[key][:3,:3]).as_quat()])
    return row
