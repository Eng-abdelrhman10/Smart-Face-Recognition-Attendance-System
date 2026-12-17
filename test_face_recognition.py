"""Choose three images and check known/unknown face recognition."""

import json
from datetime import datetime
from pathlib import Path
from tkinter import Tk, filedialog

from face_recognition import recognize_face, register_person, registered_names


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "reports" / "face_recognition_test_results.json"


def choose_image(window, title):
    path = filedialog.askopenfilename(
        parent=window,
        title=title,
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
    )
    if not path:
        raise SystemExit("Image selection cancelled. Run the script again to retry.")
    return path


def main():
    window = Tk()
    window.withdraw()
    window.attributes("-topmost", True)

    try:
        name = input("Type a name for this test person (example: Test Student): ").strip()
        if not name:
            raise SystemExit("Name cannot be empty. Run the script again.")

        if name in registered_names():
            print(f"{name} is already registered; skipping enrollment.")
        else:
            print("1/3: Choose a clear registration photo of the test person.")
            enroll_image = choose_image(window, "1/3 - Choose registration photo")
            count = register_person(name, enroll_image)
            print(f"Registered {name}. Saved reference photos: {count}")

        print("Choose a DIFFERENT photo of the SAME person.")
        known_image = choose_image(window, "2/3 - Choose another photo of the same person")

        print("3/3: Choose a photo of someone NOT registered in this project.")
        unknown_image = choose_image(window, "3/3 - Choose an unregistered person")

        results = {
            "tested_at": datetime.now().isoformat(timespec="seconds"),
            "known_person": recognize_face(known_image),
            "unknown_person": recognize_face(unknown_image),
        }

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

        print("\nKnown person result:")
        print(json.dumps(results["known_person"], indent=2, ensure_ascii=False))
        print("\nUnregistered person result:")
        print(json.dumps(results["unknown_person"], indent=2, ensure_ascii=False))
        print(f"\nResults saved to: {OUTPUT_PATH}")
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
