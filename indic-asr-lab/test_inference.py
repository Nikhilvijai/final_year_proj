import subprocess, torch
from nemo.collections.asr.models import ASRModel

subprocess.run(["ffmpeg", "-y", "-i", "data/sample.mp3", "-ac", "1", "-ar", "16000", "data/ready.wav"], check=True)
asr = ASRModel.from_pretrained("ai4bharat/indicconformer_stt_ml_hybrid_ctc_rnnt_large").to("cuda" if torch.cuda.is_available() else "cpu").eval()
for mode in ["ctc", "rnnt"]:
    asr.cur_decoder = mode
    print(mode, asr.transcribe(["data/ready.wav"], language_id="ml")[0])
