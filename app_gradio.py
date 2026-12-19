import gradio as gr
from src.predict import generate_prediction_report

def analyze_audio(audio_file):
    if audio_file is None:
        return (
            "<div style='text-align:center; padding:30px; color:#8b949e;'>Upload an audio file to evaluate</div>",
            "",
            "",
            None
        )

    audio_path = audio_file.name if hasattr(audio_file, "name") else audio_file
    report = generate_prediction_report(audio_path)

    score_card = f"""
    <div style='background-color: #161b22; border: 2px solid {report["color"]}; border-radius: 12px; padding: 24px; text-align: center;'>
        <p style='color: #8b949e; font-size: 13px; text-transform: uppercase; margin: 0; letter-spacing: 1px;'>Continuous Severity Score</p>
        <h1 style='color: {report["color"]}; font-size: 52px; font-weight: 800; margin: 8px 0;'>{report['score']}%</h1>
        <span style='background-color: {report["color"]}; color: #ffffff; padding: 6px 16px; border-radius: 20px; font-weight: bold; font-size: 13px;'>
            {report['stage']}
        </span>
    </div>
    """

    reasons_card = f"""
    <div style='background-color: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; margin-top: 12px;'>
        <h3 style='color: #f0f6fc; margin-top: 0; font-size: 16px;'>🔬 Clinical Reasoning & Biomarkers</h3>
        <ul style='color: #c9d1d9; line-height: 1.8; list-style-type: none; padding-left: 0; font-size: 14px;'>
            {''.join([f"<li style='margin-bottom: 8px;'>{r}</li>" for r in report['reasons']])}
        </ul>
    </div>
    """

    prob_card = f"""
    <div style='background-color: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px;'>
        <h3 style='color: #f0f6fc; margin-top: 0; font-size: 16px;'>📈 Probability Distribution</h3>
        
        <div style='margin-bottom: 12px;'>
            <div style='display: flex; justify-content: space-between; color: #8b949e; font-size: 13px;'>
                <span>Normal Probability</span><span><b>{report['prob_normal']}%</b></span>
            </div>
            <div style='background-color: #21262d; border-radius: 6px; height: 10px; overflow: hidden; margin-top: 4px;'>
                <div style='background-color: #2ea44f; width: {report['prob_normal']}%; height: 100%;'></div>
            </div>
        </div>

        <div style='margin-bottom: 12px;'>
            <div style='display: flex; justify-content: space-between; color: #8b949e; font-size: 13px;'>
                <span>Stage 1 Probability</span><span><b>{report['prob_stage1']}%</b></span>
            </div>
            <div style='background-color: #21262d; border-radius: 6px; height: 10px; overflow: hidden; margin-top: 4px;'>
                <div style='background-color: #d97706; width: {report['prob_stage1']}%; height: 100%;'></div>
            </div>
        </div>

        <div>
            <div style='display: flex; justify-content: space-between; color: #8b949e; font-size: 13px;'>
                <span>Stage 2 Probability</span><span><b>{report['prob_stage2']}%</b></span>
            </div>
            <div style='background-color: #21262d; border-radius: 6px; height: 10px; overflow: hidden; margin-top: 4px;'>
                <div style='background-color: #dc2626; width: {report['prob_stage2']}%; height: 100%;'></div>
            </div>
        </div>
    </div>
    """

    return score_card, reasons_card, prob_card, report["spectrogram"]

custom_css = """
body { background-color: #0d1117; color: #c9d1d9; }
.gradio-container { max-width: 1100px !important; }
"""

with gr.Blocks(title="Acoustic Depression Diagnostics", css=custom_css) as demo:
    gr.HTML("""
    <div style='text-align: center; padding: 15px 0; border-bottom: 1px solid #21262d; margin-bottom: 20px;'>
        <h1 style='color: #f0f6fc; margin: 0; font-size: 26px;'>🧠 Clinical AI: Vocal Biomarker & Multi-Stage Diagnostics</h1>
        <p style='color: #8b949e; margin-top: 4px; font-size: 14px;'>Acoustic Signal Processing & ResNet Deep Learning Analytics</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Record Voice or Upload Audio (.wav, .mp3)",
                sources=["microphone", "upload"],
                type="filepath",
            )
            run_btn = gr.Button(" Execute Diagnostic Assessment", variant="primary")

        with gr.Column(scale=1):
            out_score_card = gr.HTML("<div style='background-color: #161b22; padding: 30px; text-align: center; border-radius: 12px; color: #8b949e;'>Upload an audio file to view diagnostics</div>")
            out_reasons_card = gr.HTML()

    with gr.Row():
        with gr.Column(scale=1):
            out_prob_card = gr.HTML()
        with gr.Column(scale=1):
            out_spec = gr.Image(label="224x224 Log-Mel Spectrogram", interactive=False)

    run_btn.click(
        fn=analyze_audio,
        inputs=[audio_input],
        outputs=[out_score_card, out_reasons_card, out_prob_card, out_spec]
    )

if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)