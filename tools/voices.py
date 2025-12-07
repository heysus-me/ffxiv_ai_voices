from kokoro_onnx import Kokoro

kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")

male = []
female = []
default = ['af_alloy']

for voice_id in kokoro.voices.keys():
    if voice_id.startswith(("am_", "bm_", "cm_", "jm_")):
        male.append(voice_id)
    elif voice_id.startswith(("af_", "bf_", "cf_", "jf_")):
        female.append(voice_id)

print("Male voices:", male)
print("Female voices:", female)