import os
import gradio as gr
from paddleocr import PaddleOCR
import numpy as np
from PIL import Image

# 1. OCRの初期化
# 引数を極限まで減らし、CPU環境で最も安定する設定にします
try:
    ocr = PaddleOCR(lang="japan", use_angle_cls=True, show_log=False)
except Exception:
    # 万が一上記で失敗した場合のバックアップ初期化
    ocr = PaddleOCR(lang="japan")

def recognize_text(image):
    if image is None:
        return "画像がアップロードされていません。"
    try:
        # 画像を標準的なRGB形式に変換
        img = image.convert("RGB")
        img_array = np.array(img)
        
        # OCR実行
        result = ocr.ocr(img_array, cls=True)
        
        if not result or result[0] is None:
            return "文字は検出されませんでした。"
            
        # 認識テキストの抽出（確信度などは除き、テキストのみを結合）
        detected_lines = [line[1][0] for line in result[0]]
        return "\n".join(detected_lines)
        
    except Exception as e:
        return f"解析中にエラーが発生しました: {str(e)}"

# 2. UIの構築
# api_open=False により、現在発生しているGradioの内部バグを物理的に回避します
with gr.Blocks(api_open=False, title="PaddleOCR 日本語抽出") as demo:
    gr.Markdown("### 📝 PaddleOCR 日本語テキスト抽出器")
    gr.Markdown("画像をアップロードして「抽出」ボタンを押してください。")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="入力画像")
            btn = gr.Button("テキストを抽出", variant="primary")
        with gr.Column():
            output_text = gr.Textbox(label="認識結果", lines=15, show_copy_button=True)
    
    btn.click(
        fn=recognize_text,
        inputs=input_img,
        outputs=output_text
    )

# 3. 起動設定
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )