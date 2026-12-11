
from pathlib import Path
import shutil

api_path = Path("backend/api/research_v2.py")
frontend_path = Path("frontend/src/api.js")

api_source = api_path.read_text()
frontend_source = frontend_path.read_text()

old_url = "${API_BASE_URL}/experiment5/xrays/${xrayId}/gradcam"
new_url = "${API_BASE_URL}/research-v2/xrays/${xrayId}/gradcam"

if "def generate_research_v2_gradcam(" in api_source:
    raise SystemExit("Research V2 Grad-CAM already exists; stopping safely.")

if old_url not in frontend_source:
    raise SystemExit("Expected old frontend URL not found; stopping safely.")

# Create backups before modifying anything.
shutil.copy2(api_path, str(api_path) + ".before_gradcam_fix")
shutil.copy2(frontend_path, str(frontend_path) + ".before_gradcam_fix")

# Add imports.
api_source = api_source.replace(
    "from pathlib import Path\n",
    "from pathlib import Path\nfrom uuid import uuid4\n\nimport cv2\nimport numpy as np\n",
    1,
)
api_source = api_source.replace(
    "from fastapi import APIRouter, Depends, HTTPException\n",
    "from fastapi import APIRouter, Depends, Form, HTTPException\n"
    "from fastapi.responses import FileResponse\n",
    1,
)
api_source = api_source.replace(
    "from backend.ml.preprocessing import preprocess_image\n",
    "from backend.ml.preprocessing import preprocess_image\n"
    "from backend.ml.explainability import GradCAM\n",
    1,
)

endpoint = '''

GRADCAM_OUTPUT_DIR = ROOT / "outputs" / "research_v2_gradcam"


@router.post("/xrays/{xray_id}/gradcam")
def generate_research_v2_gradcam(
    xray_id: int,
    class_index: int = Form(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not 1 <= class_index < len(CHEXPERT_LABELS):
        raise HTTPException(
            status_code=400,
            detail="Choose a disease class index between 1 and 13.",
        )

    xray = get_xray_by_id(db, xray_id)
    if xray is None:
        raise HTTPException(status_code=404, detail="X-ray record not found.")

    image_path = Path(xray.file_path)
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="X-ray image file not found.")

    original = cv2.imread(str(image_path))
    if original is None:
        raise HTTPException(status_code=400, detail="Unable to read the X-ray image.")

    cam = None
    try:
        model, checkpoint = load_research_v2()
        image_tensor = preprocess_image(image_path).to(DEVICE)

        cam = GradCAM(
            model=model,
            target_layer=model.features[7],
            allow_activation_fallback=False,
        )

        with torch.enable_grad():
            heatmap = cam.generate(image_tensor, class_index)

        if not np.isfinite(heatmap).all():
            raise RuntimeError("Grad-CAM produced non-finite values.")

        if float(np.max(heatmap) - np.min(heatmap)) < 1e-8:
            raise RuntimeError("Grad-CAM map is flat for this image and class.")

        overlay = cam.create_overlay(original, heatmap, alpha=0.4)

        GRADCAM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = GRADCAM_OUTPUT_DIR / (
            f"xray_{xray_id}_class_{class_index}_{uuid4().hex[:8]}.jpg"
        )

        if not cv2.imwrite(str(output_path), overlay):
            raise RuntimeError("Could not save the Grad-CAM image.")

        return FileResponse(
            str(output_path),
            media_type="image/jpeg",
            filename=output_path.name,
            headers={
                "X-Explanation-Method": "research-v2-efficientnet-gradcam",
                "X-Checkpoint-Epoch": str(checkpoint.get("epoch", "unknown")),
                "X-Research-Only": "true",
            },
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Research V2 Grad-CAM failed: {error}",
        )
    finally:
        if cam is not None:
            cam.close()
'''

api_path.write_text(api_source + endpoint)
frontend_path.write_text(frontend_source.replace(old_url, new_url, 1))

print("Patch applied. Backups created.")
