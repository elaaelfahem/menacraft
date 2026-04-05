import os
import glob
import numpy as np

# Change this if your images are in a different folder
IMAGE_FOLDER = "real_crashes"

def main():
    print("==================================================")
    print("TruthLens — DINOv2 Baseline Builder")
    print("==================================================")
    
    if not os.path.exists(IMAGE_FOLDER):
        os.makedirs(IMAGE_FOLDER)
        print(f"❌ Could not find folder '{IMAGE_FOLDER}'")
        print(f"   I just created it for you.")
        print(f"   Please put 20+ images of REAL, AUTHENTIC crashes inside it,")
        print(f"   then run this script again.")
        return

    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGE_FOLDER, ext)))
        
    if len(image_paths) == 0:
        print(f"❌ The folder '{IMAGE_FOLDER}' is empty.")
        print(f"   Please put REAL crash images inside it and run again.")
        return

    print(f"📂 Found {len(image_paths)} images in '{IMAGE_FOLDER}'")
    print("⏳ Loading DINOv2 AI Model (this might take a few seconds)...")
    
    from layer2_semantic import _load_dinov2, _get_dinov2_embedding
    
    try:
        proc, model = _load_dinov2()
    except Exception as e:
        print(f"❌ Failed to load DINOv2: {e}")
        return

    embeddings = []
    for i, path in enumerate(image_paths, 1):
        print(f"   [{i}/{len(image_paths)}] Extracting physics data: {os.path.basename(path)}")
        try:
            emb = _get_dinov2_embedding(path)
            embeddings.append(emb)
        except Exception as e:
            print(f"      ⚠ Error on {path}: {e}")

    if not embeddings:
        print("❌ Failed to extract any embeddings.")
        return

    print("\n💾 Saving baseline data...")
    os.makedirs("baseline_data", exist_ok=True)
    baseline_array = np.array(embeddings)
    np.save("baseline_data/baseline_embeddings.npy", baseline_array)
    
    print("✅ SUCCESS!")
    print(f"   Saved reference baseline for {len(embeddings)} crashes.")
    print("   Layer 2 will now correctly detect physical outliers using Mahalanobis distance.")
    print("==================================================")

if __name__ == "__main__":
    main()
