import json
import os
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer, SetLogLevel

import sys
import conversar
from groq import Groq

SetLogLevel(-1)

FRASE = "acorda jone"
CONF_MIN = 0.7

pasta = os.path.dirname(os.path.abspath(__file__))
model = Model(os.path.join(pasta, "modelos", "vosk-model-small-pt-0.3"))
fila = queue.Queue()

def callback(indata, frames, time, status):
    fila.put(bytes(indata))

def esperar_chamado():
    rec = KaldiRecognizer(model, 16000, json.dumps([FRASE, "[unk]"]))
    rec.SetWords(True)

    with sd.RawInputStream(samplerate=16000, blocksize=4000,
                           dtype="int16", channels=1, callback=callback):
        while True:
            dados = fila.get()
            if rec.AcceptWaveform(dados):
                res = json.loads(rec.Result())
                palavras = res.get("result", [])
                texto = " ".join(p["word"] for p in palavras)
                if texto == FRASE and all(p["conf"] >= CONF_MIN for p in palavras):
                    while not fila.empty():
                        fila.get()
                    return True

if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("Falta a variável de ambiente GROQ_API_KEY.")

    client = Groq()  # criado uma vez, reaproveitado em todas as conversas

    while True:
        print("Dormindo... diga 'acorda jone'")
        esperar_chamado()
        print("Acordei!")
        conversar.atender(client)