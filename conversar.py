import asyncio
import json
import os
import sys
import wave
from pathlib import Path

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
from groq import Groq

from memoria import (
    nova_sessao,
    salvar_mensagem,
    ultimas_mensagens,
    carregar_fatos,
    salvar_fato,
)

PASTA = Path(__file__).resolve().parent

DISPOSITIVO = "notebook"
DURACAO = 15             # segundos de gravação
TAXA = 16000            # 16 kHz, bom para reconhecimento de voz
LIMIAR_SILENCIO = 300   # ajuste conforme o ruído do seu microfone (escala int16)
ARQUIVO = str(PASTA / "gravacao.wav")
ARQUIVO_RESPOSTA = str(PASTA / "resposta.mp3")
MODELO_FALA = "whisper-large-v3-turbo"   # fala -> texto
MODELO_CHAT = "openai/gpt-oss-120b"      # conversa (confira o nome atual na Groq)
VOZ = "pt-BR-AntonioNeural"            # outra opção: pt-BR-FranciscaNeural

ALUCINACOES_SILENCIO = {
    "obrigado",
    "obrigada",
    "obrigado por assistir",
    "obrigada por assistir",
    "valeu",
    "tchau",
    "e aí"
    "até a próxima",
    "ate a proxima",
    "legendado por",
}

# Define quem o robô é e como ele deve responder.
PERSONALIDADE = (
    "Você é Jhony um assistente "
    "Suas caracteristicas são simpatico, curioso e as vezes um pouco ironico. "
    "Responda sempre em português do Brasil, em no máximo duas frases curtas, respostas curtas podem ter so uma frase, "
    "num tom de conversa, como se estivesse falando em voz alta. "
    "Não use listas, emojis nem símbolos."
)

# Instruções para a IA que decide o que vale guardar na memória longa.
PROMPT_FATOS = (
    "Você decide o que vale guardar na memória de longo prazo de um assistente "
    "chamado Jhony, a partir da fala do Marcelo. "
    "Existem dois tipos de fato. "
    "O tipo 'marcelo' é algo duradouro sobre o Marcelo: nomes de pessoas e bichos, "
    "projetos, preferências, rotina, objetivos, decisões. "
    "O tipo 'jhony' é algo duradouro sobre o próprio Jhony: o nome dele, o jeito "
    "de ser, o que o Marcelo quer que ele faça ou lembre sempre. "
    "Se o Marcelo pedir para guardar, lembrar ou anotar algo, guarde, mesmo que "
    "pareça simples. "
    "Ignore perguntas, cumprimentos e assuntos passageiros. "
    "Nunca guarde senhas, chaves, números de documentos ou de cartões, "
    "nem dados bancários. "
    "Escreva cada fato como uma frase curta e completa, em terceira pessoa, "
    "começando por 'Marcelo' nos fatos do tipo marcelo e por 'Jhony' nos do tipo jhony. "
    "Não repita fatos que já estão na lista de fatos conhecidos. "
    "Responda somente com uma lista JSON de objetos, por exemplo "
    '[{"sobre": "marcelo", "fato": "Marcelo está montando um robô"}, '
    '{"sobre": "jhony", "fato": "Jhony é o nome do assistente, escrito com J e H"}]. '
    "Se não houver nada a guardar, responda []."
)


# TAXA e DURACAO já existem no seu código
LIMIAR = 500            # RMS em escala int16 (0 a 32767); abaixo disso = silêncio
SILENCIO_MAX = 2      # segundos de silêncio para parar
ESPERA_INICIO = 5.0     # máximo de segundos esperando você começar a falar
BLOCO_SEC = 0.1

def gravar():
    print("Fale agora...")
    tam_bloco = int(TAXA * BLOCO_SEC)
    max_blocos = int(DURACAO / BLOCO_SEC)

    blocos = []
    falou = False
    silencio = 0.0
    espera = 0.0

    with sd.InputStream(samplerate=TAXA, channels=1, dtype="int16") as stream:
        for _ in range(max_blocos):
            bloco, _ = stream.read(tam_bloco)
            rms = np.sqrt(np.mean(bloco.astype(np.float32) ** 2))

            if rms > LIMIAR:
                falou = True
                silencio = 0.0
                blocos.append(bloco)
            elif falou:
                blocos.append(bloco)
                silencio += BLOCO_SEC
                if silencio >= SILENCIO_MAX:
                    break
            else:
                espera += BLOCO_SEC
                if espera >= ESPERA_INICIO:
                    break

    if not blocos:
        return np.array([], dtype="int16")

    return np.concatenate(blocos).reshape(-1)

def nivel_rms(audio):
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def limpar_pontuacao(texto):
    return texto.lower().strip(" .!?,;:\"'")


def salvar_wav(audio, caminho):
    with wave.open(caminho, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)  # 16 bits = 2 bytes
        f.setframerate(TAXA)
        f.writeframes(audio.tobytes())


def transcrever(client, caminho):
    with open(caminho, "rb") as f:
        resposta = client.audio.transcriptions.create(
            file=(caminho, f.read()),
            model=MODELO_FALA,
            language="pt",
        )
    return resposta.text


def montar_personalidade(fatos):
    sobre_jhony = [t for cat, t in fatos if cat == "jhony"]
    sobre_marcelo = [t for cat, t in fatos if cat != "jhony"]
    texto = PERSONALIDADE
    if sobre_jhony:
        lista = "\n".join(f"- {f}" for f in sobre_jhony)
        texto += "\nO que você sabe sobre você mesmo:\n" + lista
    if sobre_marcelo:
        lista = "\n".join(f"- {f}" for f in sobre_marcelo)
        texto += "\nO que você sabe sobre o Marcelo:\n" + lista
    return texto


def conversar(client, texto, historico, fatos):
    mensagens = [{"role": "system", "content": montar_personalidade(fatos)}]
    mensagens += historico
    mensagens.append({"role": "user", "content": texto})
    resposta = client.chat.completions.create(
        model=MODELO_CHAT,
        messages=mensagens,
    )
    return resposta.choices[0].message.content


def extrair_fatos(client, texto, fatos_conhecidos):
    conhecidos = "\n".join(f"- {f}" for f in fatos_conhecidos) or "(nenhum)"
    pedido = f"Fatos já conhecidos:\n{conhecidos}\n\nFala do Marcelo:\n{texto}"
    try:
        resposta = client.chat.completions.create(
            model=MODELO_CHAT,
            messages=[
                {"role": "system", "content": PROMPT_FATOS},
                {"role": "user", "content": pedido},
            ],
            extra_body={"reasoning_effort": "low"},
        )
        bruto = resposta.choices[0].message.content.strip()
        bruto = bruto.replace("```json", "").replace("```", "").strip()
        itens = json.loads(bruto)
    except Exception:
        print("(não consegui extrair fatos desta vez)")
        return []
    if not isinstance(itens, list):
        return []
    resultado = []
    for item in itens:
        if not isinstance(item, dict):
            continue
        sobre = "jhony" if item.get("sobre") == "jhony" else "marcelo"
        fato = str(item.get("fato", "")).strip()[:300]
        if fato:
            resultado.append((sobre, fato))
    return resultado


async def _gerar_voz(texto, caminho):
    comunicacao = edge_tts.Communicate(texto, VOZ)
    await comunicacao.save(caminho)


def falar(texto):
    asyncio.run(_gerar_voz(texto, ARQUIVO_RESPOSTA))
    dados, taxa = sf.read(ARQUIVO_RESPOSTA)
    sd.play(dados, taxa)
    sd.wait()


def atender(client):
    texto = "Acordei papai"
    falar(texto)
    falas = []    
    while True :
        # Um ciclo completo: ouve, entende, responde, fala e guarda fatos.
        audio = gravar()
        if audio.size == 0:
            print("Silêncio detectado, encerrando conversa.")
            break
            
        salvar_wav(audio, ARQUIVO)

        rms = nivel_rms(audio)
        print("Entendendo o que você disse...")
        texto = transcrever(client, ARQUIVO)
        print("Você disse:", texto)

        texto_limpo = limpar_pontuacao(texto)
        eh_alucinacao_em_silencio = (
            rms < LIMIAR_SILENCIO and texto_limpo in ALUCINACOES_SILENCIO
        )

        
        sessao = nova_sessao()
        historico = ultimas_mensagens(10)  # carrega antes de salvar a pergunta nova
        fatos = carregar_fatos()
        resposta = conversar(client, texto, historico, fatos)
        salvar_mensagem(sessao, DISPOSITIVO, "user", texto)
        salvar_mensagem(sessao, DISPOSITIVO, "assistant", resposta)
       
        falar(resposta)

        falas.append(texto)

    if falas:
        fatos = carregar_fatos()
        conhecidos = [t for _, t in fatos]
        conversa_toda = "\n".join(falas)
        for sobre, fato in extrair_fatos(client, conversa_toda, conhecidos):
            salvar_fato(sobre, fato)
            print("Guardei:", fato)    


if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("Falta a variável de ambiente GROQ_API_KEY.")
    atender(Groq())