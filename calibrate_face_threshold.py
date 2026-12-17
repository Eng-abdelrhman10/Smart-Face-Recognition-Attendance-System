"""Compare ArcFace distances on known and unregistered LFW photos.

Choose several photos from one registered person's folder, then several photos
from one person's folder who is not in the registry. This script reports a
candidate threshold but never changes arcface_config.json automatically.
"""

from pathlib import Path
from tkinter import Tk, filedialog

import pandas as pd

from face_recognition import recognize_face, register_person, registered_names


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "reports" / "threshold_calibration.csv"


def choose_images(window, title):
    selected = filedialog.askopenfilenames(
        parent=window,
        title=title,
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")],
    )
    if not selected:
        raise SystemExit("No images selected. Run the script again to retry.")
    if len(selected) > 10:
        raise SystemExit(
            f"You selected {len(selected)} images. The maximum is 10; retry with fewer images."
        )
    return list(selected)


def main():
    window = Tk()
    window.withdraw()
    window.attributes("-topmost", True)

    try:
        name = input(
            "Name for the calibration person (example: George Bush calibration): "
        ).strip()
        if not name:
            raise SystemExit("Name cannot be empty. Run the script again.")

        reference_image = None
        if name in registered_names():
            print(f"{name} is already registered; keeping the existing reference.")
        else:
            print("Choose ONE reference photo to register for this person.")
            reference_image = filedialog.askopenfilename(
                parent=window,
                title="Choose one reference photo to register",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")],
            )
            if not reference_image:
                raise SystemExit("No reference photo selected. Run again to retry.")
            count = register_person(name, reference_image)
            print(f"Registered {name}; saved reference photos: {count}")

        print("For a quick check, select 1-3 DIFFERENT photos of this SAME person.")
        known_images = choose_images(window, "Known person: select several different photos")
        if reference_image:
            reference_key = str(Path(reference_image).resolve()).casefold()
            known_images = [
                path for path in known_images
                if str(Path(path).resolve()).casefold() != reference_key
            ]
        if not known_images:
            raise SystemExit("Choose test photos different from the registration photo.")

        print("For a quick check, select 1-3 photos of someone NOT registered.")
        unknown_images = choose_images(window, "Unknown person: select several photos")

        rows = []
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        for expected, images in (("known", known_images), ("unknown", unknown_images)):
            for image_path in images:
                print(f"Processing {expected} image: {Path(image_path).name}", flush=True)
                row = {
                    "expected": expected,
                    "image": str(image_path),
                    "predicted_name": None,
                    "accepted": False,
                    "distance": None,
                    "message": "Processing",
                }
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)
                try:
                    result = recognize_face(image_path)
                except Exception as exc:
                    result = {
                        "name": None,
                        "known": False,
                        "distance": None,
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                row.update(
                    {
                        "predicted_name": result.get("name"),
                        "accepted": bool(result.get("known", False)),
                        "distance": result.get("distance"),
                        "message": result.get("message"),
                    }
                )
                print(
                    f"{expected:7} | {Path(image_path).name:35} | "
                    f"distance={result.get('distance', 'N/A')} | "
                    f"accepted={result.get('known', False)}",
                    flush=True,
                )
                # Preserve progress if a later image is slow or the run is stopped.
                pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)

        results = pd.DataFrame(rows)
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(OUTPUT_PATH, index=False)

        known_rows = results[results["expected"] == "known"]
        unknown_rows = results[results["expected"] == "unknown"]
        known_distances = known_rows["distance"].dropna().astype(float)
        unknown_distances = unknown_rows["distance"].dropna().astype(float)

        if known_distances.empty or unknown_distances.empty:
            print("\nCould not recommend a threshold: valid distances are missing.")
        else:
            candidates = sorted(
                set(known_distances.tolist() + unknown_distances.tolist())
            )
            best = None
            for threshold in candidates:
                # A known face with no embedding is a false reject. An unknown
                # face with no embedding is rejected, so it is not a false accept.
                false_rejects = int((known_distances > threshold).sum())
                false_rejects += int(known_rows["distance"].isna().sum())
                false_accepts = int((unknown_distances <= threshold).sum())
                false_reject_rate = false_rejects / len(known_rows)
                false_accept_rate = false_accepts / len(unknown_rows)
                balanced_error = (false_reject_rate + false_accept_rate) / 2
                score = (balanced_error, threshold)
                if best is None or score < best[0]:
                    best = (score, false_reject_rate, false_accept_rate)

            threshold = best[0][1]
            print("\nSample-based threshold suggestion (review before changing config):")
            print(f"Candidate threshold: {threshold:.4f}")
            print(f"False reject rate:   {best[1]:.1%}")
            print(f"False accept rate:   {best[2]:.1%}")
            print("This is a small LFW sample, not a final guarantee.")

        print(f"\nPer-image results saved to: {OUTPUT_PATH}")
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
