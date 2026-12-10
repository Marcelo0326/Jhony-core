import os
from pathlib import Path

import mysql.connector
from dotenv import load_dotenv

load_dotenv()

PASTA = Path(__file__).resolve().parent

load_dotenv()


PASTA = Path(__file__).resolve().parent


def conectar(com_banco=True):
    ca = Path(os.environ.get("DB_CA", "ca.pem"))
    if not ca.is_absolute():
        ca = PASTA / ca
    if not ca.exists():
        raise FileNotFoundError(f"Não achei o certificado em: {ca}")

    config = {
        "host": os.environ["DB_HOST"],
        "port": int(os.environ.get("DB_PORT")),
        "user": os.environ["DB_USER"],
        "password": os.environ["DB_PASSWORD"],
        "ssl_ca": str(ca),
        "ssl_verify_cert": True,
        "ssl_verify_identity": True,
    }
    if com_banco:
        config["database"] = os.environ["DB_NAME"]
    return mysql.connector.connect(**config)