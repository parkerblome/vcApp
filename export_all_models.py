import torch
import torch.nn as nn
import os
import subprocess
import tensorflow as tf

# Reuse PolicyNet from train_no_nudge.py
class PolicyNet(nn.Module):
    def __init__(self, state_size=167, move_size=113):
        super(PolicyNet, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_size + move_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1) # Output a single score for the state-move pair
        )

    def forward(self, state, move):
        x = torch.cat([state, move], dim=1)
        return self.fc(x)

def export_to_tflite(model, path):
    print(f"Exporting to TFLite to {path}...")
    model.eval()
    
    onnx_path = "temp.onnx"
    dummy_state = torch.randn(1, 167)
    dummy_move = torch.randn(1, 113)
    torch.onnx.export(model, (dummy_state, dummy_move), onnx_path, 
                      input_names=['state', 'move'], output_names=['output'],
                      dynamic_axes={'state': {0: 'batch_size'}, 'move': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    
    try:
        # Corrected flag from --skip_onnx_sim to -nuo
        subprocess.run(["py", "-m", "onnx2tf", "-i", onnx_path, "-o", "saved_model", "-ow", "-nuo"], check=True)
        
        # Convert saved_model to tflite using tensorflow
        converter = tf.lite.TFLiteConverter.from_saved_model("saved_model")
        tflite_model = converter.convert()
        with open(path, "wb") as f:
            f.write(tflite_model)
        print(f"Model exported successfully to {path}")
    except Exception as e:
        print(f"Export failed for {path}: {e}")

def main():
    script_dir = "trainer"
    assets_dir = os.path.join("VietnamesePokerApp", "app", "src", "main", "assets")
    
    models_to_export = {
        "vcpoker_medium.pth": "vcpoker_medium.tflite",
        "vcpoker_from_scratch.pth": "vcpoker_from_scratch.tflite",
        "vcpoker_from_medium_pretrain.pth": "vcpoker_from_medium_pretrain.tflite"
    }
    
    for pth_name, tflite_name in models_to_export.items():
        pth_path = os.path.join(script_dir, pth_name)
        tflite_path = os.path.join(assets_dir, tflite_name)
        
        if os.path.exists(pth_path):
            print(f"Processing {pth_path}...")
            model = PolicyNet()
            model.load_state_dict(torch.load(pth_path, map_location='cpu'))
            export_to_tflite(model, tflite_path)
        else:
            print(f"Warning: {pth_path} not found.")

if __name__ == "__main__":
    main()
