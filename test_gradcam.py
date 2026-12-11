import cv2

from backend.ml.explainability import GradCAM
from backend.ml.model_loader import load_densenet_model
from backend.ml.preprocessing import preprocess_image


# Path of the uploaded X-ray image
IMAGE_PATH = "data/uploads/34ada68386b24c048e65786d6e5203be.jpg"

# Output path for the Grad-CAM overlay
OUTPUT_PATH = "outputs/gradcam_test.jpg"


def main():
    # Load the DenseNet121 model
    model = load_densenet_model()

    # DenseNet121's final convolutional feature block
    target_layer = model.features.denseblock4

    # Create Grad-CAM object
    gradcam = GradCAM(
        model=model,
        target_layer=target_layer,
    )

    try:
        # Preprocess the X-ray image
        image_tensor = preprocess_image(IMAGE_PATH)

        # Move image tensor to the model's device
        image_tensor = image_tensor.to(
            next(model.parameters()).device
        )

        # Generate heatmap for class index 2: Cardiomegaly
        heatmap = gradcam.generate(
            image_tensor=image_tensor,
            class_index=2,
        )

        # Read the original X-ray image
        original_image = cv2.imread(IMAGE_PATH)

        if original_image is None:
            raise FileNotFoundError(
                f"Could not read image: {IMAGE_PATH}"
            )

        # Create heatmap overlay
        overlay = gradcam.create_overlay(
            original_image=original_image,
            heatmap=heatmap,
            alpha=0.4,
        )

        # Create output directory if necessary
        output_path = Path(OUTPUT_PATH)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save the overlay image
        success = cv2.imwrite(
            str(output_path),
            overlay,
        )

        if not success:
            raise RuntimeError(
                f"Could not save Grad-CAM overlay to: {OUTPUT_PATH}"
            )

        print("Grad-CAM generation successful!")
        print("Heatmap shape:", heatmap.shape)
        print("Heatmap minimum:", float(heatmap.min()))
        print("Heatmap maximum:", float(heatmap.max()))
        print("Overlay saved to:", OUTPUT_PATH)

    finally:
        # Release Grad-CAM hooks even if generation fails
        gradcam.close()


if __name__ == "__main__":
    main()
