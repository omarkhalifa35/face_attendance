"""Member 4 - evaluate, compare, pick best model, test recognition + Unknown."""
import numpy as np

from member4_evaluation_recognition import (DATA_DIR, FaceRecognizer, evaluate_all,
                                            robustness_test)

results = evaluate_all(show=False)
print(results.round(4).to_string(index=False))

print("\n--- Lighting / quality test ---")
print(robustness_test(show=False).round(3).to_string(index=False))

print("\n--- Recognition test ---")
rec = FaceRecognizer()
print("Threshold:", rec.threshold)
print("Known face  ->", rec.recognize(np.load(DATA_DIR / "X_test_images.npy")[0]))
print("Noise image ->", rec.recognize(np.random.rand(100, 100)))
print("Step 4 done. See the reports/ folder.")
