import joblib
import pandas as pd

from config import PIPELINE_PATH


def main() -> None:
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan di {PIPELINE_PATH}. Jalankan 'python src/train.py' terlebih dahulu."
        )

    pipeline = joblib.load(PIPELINE_PATH)

    # Contoh simulasi 2 profil kafe/restoran baru
    new_places = pd.DataFrame(
        [
            {
                "avg cost (two people)": 500,
                "num of ratings": 120,
                "online_order": "Yes",
                "table booking": "No",
            },
            {
                "avg cost (two people)": 1500,
                "num of ratings": 850,
                "online_order": "Yes",
                "table booking": "Yes",
            },
        ]
    )

    predictions = pipeline.predict(new_places)
    new_places["estimated_rating"] = predictions.round(2)

    print("=== HASIL ESTIMASI RATING DATA BARU ===")
    print(new_places.to_string(index=False))


if __name__ == "__main__":
    main()
