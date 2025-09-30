from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
import io
from PIL import Image

# --- Model Loading Configuration ---
# NOTE: This requires a GPU with significant VRAM (e.g., 24GB or more).
# Quantization can help reduce memory usage.
MODEL_ID = "THUDM/cogvlm-chat-hf"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# Use quantization to reduce VRAM usage if needed
# You might need to adjust this or remove it depending on your GPU.
# For 8-bit, you might need 32GB VRAM.
# For 4-bit, you might need 16GB VRAM.
quantization_config = BitsAndBytesConfig(
    load_in_8bit=False,
    load_in_4bit=True
)

# --- FastAPI App Initialization ---
app = FastAPI(
    title="CogVLM Radiology Report API",
    description="A conceptual API for generating radiology reports from images using a Vision-Language Model (VLM). ⚠️ FOR DEMONSTRATION ONLY."
)

# --- Model and Tokenizer Loading ---
try:
    print(f"Loading model {MODEL_ID} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    
    # Load the model with appropriate dtype and device_map
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="auto"
    )
    print("Model loaded successfully.")
    MODEL_LOADED = True
except Exception as e:
    print(f"Failed to load the model. Ensure you have the necessary GPU and Hugging Face token. Error: {e}")
    MODEL_LOADED = False

# --- Pydantic Model for API Response ---
class RadiologyReport(BaseModel):
    report: str
    disclaimer: str = "This report is AI-generated and for demonstration purposes only. It must not be used for any medical diagnosis or treatment."

# --- API Endpoint Definition ---
@app.post("/v1/radiology/generate-report", response_model=RadiologyReport)
async def generate_radiology_report(
    image_file: UploadFile = File(...)
):
    """
    Generates a conceptual radiology report by analyzing an uploaded image using a Vision-Language Model.
    
    - **image_file**: The radiology image (e.g., X-ray, CT scan) to be analyzed.
    """
    
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model is not available. Please check server logs.")
    
    try:
        # Read the image bytes from the uploaded file
        image_bytes = await image_file.read()
        
        # Open the image using Pillow
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process the image file. Please ensure it's a valid image format.")
    
    # --- Construct the Prompt for CogVLM ---
    # The prompt guides the model to produce the desired output format.
    prompt = "Describe the key findings in this radiology image and generate a structured report. The report should have a 'Findings' section followed by an 'Impression' section. The Impression should summarize the key finding."
    
    # --- Generate the Report using the VLM ---
    try:
        # CogVLM's generate method handles both image and text input.
        # It's a key feature that separates it from text-only models.
        inputs = model.build_conversation_input_ids(
            tokenizer=tokenizer,
            query=prompt,
            history=[],
            images=[image]
        )
        
        inputs = {
            'input_ids': inputs['input_ids'].unsqueeze(0).to(DEVICE),
            'token_type_ids': inputs['token_type_ids'].unsqueeze(0).to(DEVICE),
            'attention_mask': inputs['attention_mask'].unsqueeze(0).to(DEVICE),
            'images': [[inputs['images'][0].to(DEVICE).to(DTYPE)]]
        }
        
        # Generation arguments
        gen_kwargs = {
            "max_new_tokens": 512,
            "pad_token_id": 128002, # For Llama-3 based models
            "eos_token_id": 128009 # For Llama-3 based models
        }
        
        with torch.no_grad():
            output = model.generate(**inputs, **gen_kwargs)
        
        generated_text = tokenizer.decode(output[0])
        
        # Post-process the generated text
        report_content = generated_text.split("assistant\n")[1].strip()
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating report from model: {e}")
    
    return RadiologyReport(
        report=report_content
    )

