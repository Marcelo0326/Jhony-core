import uuid

from banco import conectar


def nova_sessao():
    return str(uuid.uuid4())


def salvar_mensagem(sessao_id, dispositivo, papel, texto):
    con = conectar()
    cur = con.cursor()
    cur.execute(
        "INSERT INTO mensagens (sessao_id, dispositivo, papel, texto) "
        "VALUES (%s, %s, %s, %s)",
        (sessao_id, dispositivo, papel, texto),
    )
    con.commit()
    cur.close()
    con.close()


def ultimas_mensagens(limite=10):
    con = conectar()
    cur = con.cursor()
    cur.execute(
        "SELECT papel, texto FROM mensagens ORDER BY id DESC LIMIT %s",
        (limite,),
    )
    linhas = cur.fetchall()
    cur.close()
    con.close()
    linhas.reverse()  # volta para a ordem cronológica
    return [{"role": papel, "content": texto} for papel, texto in linhas]


def carregar_fatos():
    # Devolve uma lista de (categoria, texto), por exemplo ("jhony", "...").
    con = conectar()
    cur = con.cursor()
    cur.execute("SELECT categoria, texto FROM fatos ORDER BY id")
    fatos = [(linha[0], linha[1]) for linha in cur.fetchall()]
    cur.close()
    con.close()
    return fatos


def salvar_fato(categoria, texto):
    # Só grava se esse fato exato ainda não existir na tabela.
    con = conectar()
    cur = con.cursor()
    cur.execute("SELECT id FROM fatos WHERE texto = %s", (texto,))
    if cur.fetchone() is None:
        cur.execute(
            "INSERT INTO fatos (categoria, texto) VALUES (%s, %s)",
            (categoria, texto),
        )
        con.commit()
    cur.close()
    con.close()