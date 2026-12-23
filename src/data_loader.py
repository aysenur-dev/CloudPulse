from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd

from .settings import load_sources, source_path


MACHINE_IDS = tuple(
    f"OS_{i:03d}" for i in range(1, 36)
)

SPLITS = ("Train", "Validation", "Test")
HORIZONS = (5, 15, 30, 60)
HISTORY_SLOTS = 289

SPLIT_SLOTS = {
    "Train": 61902,
    "Validation": 20634,
    "Test": 20634,
}

REQUIRED_COLUMNS = (
    "machine_id",
    "bucket_start_utc",
    "timestamp",
    "cpu_original",
    "cpu_usage",
    "raw_measurement_count",
    "is_observed",
    "was_missing",
    "is_imputed",
    "target_eligible",
    "steps_since_observed",
    "veri_bolumu",
)


def validate_machine(machine_id):

    if machine_id not in MACHINE_IDS:
        raise ValueError(
            f"Gecersiz sunucu: {machine_id}"
        )

    return machine_id


def validate_split(split):

    if split not in SPLITS:
        raise ValueError(
            f"Gecersiz veri bolumu: {split}"
        )

    return split


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def find_expected_sha(obj, filename):

    candidates = []

    def walk(node):

        if isinstance(node, dict):

            sha = node.get("sha256")

            if isinstance(sha, str) and len(sha) == 64:

                matches = any(
                    isinstance(value, str)
                    and value.replace("\\", "/").split("/")[-1]
                    == filename
                    for value in node.values()
                )

                if matches:
                    candidates.append(sha.lower())

            for value in node.values():
                walk(value)

        elif isinstance(node, list):

            for value in node:
                walk(value)

    walk(obj)

    unique = set(candidates)

    if len(unique) != 1:
        raise ValueError(
            f"Manifestoda tekil SHA256 bulunamadi: {filename}"
        )

    return unique.pop()


@lru_cache(maxsize=32)
def check_file(
    path_string,
    expected_sha,
    size,
    modified
):

    actual = sha256_file(path_string)

    if actual != expected_sha:
        raise ValueError(
            f"SHA256 uyusmazligi: {path_string}"
        )

    return True


def verified_source(source_id):

    path = Path(source_path(source_id))

    if not path.is_file():
        raise FileNotFoundError(path)

    expected = find_expected_sha(
        load_sources(),
        path.name
    )

    stat = path.stat()

    check_file(
        str(path),
        expected,
        stat.st_size,
        stat.st_mtime_ns
    )

    return path


def validate_frame(frame, machine_id, split):

    missing_columns = set(
        REQUIRED_COLUMNS
    ) - set(frame.columns)

    if missing_columns:
        raise ValueError(
            f"Eksik sutunlar: {missing_columns}"
        )

    if len(frame) != SPLIT_SLOTS[split]:
        raise ValueError(
            f"Beklenmeyen slot sayisi: {len(frame)}"
        )

    if not frame["machine_id"].eq(machine_id).all():
        raise ValueError("Sunucu kimligi uyusmazligi.")

    if not frame["veri_bolumu"].eq(split).all():
        raise ValueError("Veri bolumu uyusmazligi.")

    if frame["timestamp"].duplicated().any():
        raise ValueError("Tekrar zaman kaydi var.")

    delta = frame["timestamp"].diff().dropna()

    if not delta.eq(
        pd.Timedelta(minutes=5)
    ).all():
        raise ValueError("Kronoloji bozuk.")

    observed = frame["is_observed"].astype(bool)
    imputed = frame["is_imputed"].astype(bool)
    eligible = frame["target_eligible"].astype(bool)

    if (observed & imputed).any():
        raise ValueError("Olcum turleri cakisiyor.")

    if (eligible & ~observed).any():
        raise ValueError("Yapay hedef bulundu.")

    values = pd.to_numeric(
        frame["cpu_usage"],
        errors="raise"
    ).dropna()

    if not np.isfinite(values).all():
        raise ValueError("Sonlu olmayan CPU degeri.")

    if not values.between(0, 100).all():
        raise ValueError("CPU araligi hatali.")

    return True


def load_split(machine_id, split):

    validate_machine(machine_id)
    validate_split(split)

    path = verified_source(f"data:{split}")

    frame = pd.read_parquet(
        path,
        filters=[
            ("machine_id", "==", machine_id)
        ]
    )

    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"],
        utc=True
    )

    frame["bucket_start_utc"] = pd.to_datetime(
        frame["bucket_start_utc"],
        utc=True
    )

    frame = frame.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    validate_frame(
        frame,
        machine_id,
        split
    )

    return frame


def load_machine_data(machine_id):

    validate_machine(machine_id)

    frames = [
        load_split(machine_id, split)
        for split in SPLITS
    ]

    result = pd.concat(
        frames, ignore_index=True
    )

    result = result.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if len(result) != 103170:
        raise ValueError("Toplam slot sayisi hatali.")

    if result["timestamp"].duplicated().any():
        raise ValueError("Tekrarlanan zaman kaydi.")

    if not result["timestamp"].diff().dropna().eq(
        pd.Timedelta(minutes=5)
    ).all():
        raise ValueError("Bolum kronolojisi hatali.")

    return result


def history_until(
    machine_data,
    forecast_time,
    slots=HISTORY_SLOTS
):

    if not isinstance(slots, int) or slots < 1:
        raise ValueError("Gecersiz pencere uzunlugu.")

    origin = pd.Timestamp(forecast_time)

    if origin.tzinfo is None:
        raise ValueError("UTC bilgisi gerekli.")

    origin = origin.tz_convert("UTC")

    if machine_data["machine_id"].nunique() != 1:
        raise ValueError("Tek sunucu gerekli.")

    # Gelecekteki veriler model girdisinden ayrilir.

    history = machine_data.loc[
        machine_data["timestamp"] <= origin
    ].sort_values(
        "timestamp"
    ).tail(slots).copy()

    if len(history) != slots:
        raise ValueError("Yetersiz gecmis veri.")

    if history["timestamp"].iloc[-1] != origin:
        raise ValueError(
            "Tahmin ani zaman izgarasinda yok."
        )

    if not history["timestamp"].diff().dropna().eq(
        pd.Timedelta(minutes=5)
    ).all():
        raise ValueError("Pencere kronolojisi bozuk.")

    if not history["timestamp"].le(origin).all():
        raise ValueError("Gelecek veri sizintisi.")

    return history.reset_index(drop=True)


def load_test_reference(machine_id, horizon):

    validate_machine(machine_id)

    if horizon not in HORIZONS:
        raise ValueError("Gecersiz tahmin ufku.")

    path = verified_source(
        f"test_predictions:{horizon}"
    )

    # Yalnizca degerlendirme ve gorsellestirme.

    frame = pd.read_parquet(
        path,
        filters=[
            ("machine_id", "==", machine_id)
        ]
    )

    return frame.reset_index(drop=True)


def load_test_performance():

    path = verified_source(
        "test_performance"
    )

    return pd.read_csv(path)
