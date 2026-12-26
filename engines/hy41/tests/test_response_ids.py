"""A /v1/responses id must keep meaning one conversation, also after the server restarts."""
from cpu_server import EOS, THINK_END, Server, run

REPLY = [THINK_END, *b"ok", EOS]


def test_id_from_before_a_restart_is_unknown():
    with Server(REPLY) as s:
        old = s.post("/v1/responses", {"input": "Hi, I am Alice."})["id"]
    with Server(REPLY) as s:
        s.post("/v1/responses", {"input": "Bob's secret"})
        status, raw = s.request("/v1/responses", {"previous_response_id": old, "input": "Who am I?"})
        assert status == 404, (status, raw, s.prompts()[-1])
        assert s.request("/v1/responses/" + old)[0] == 404


def test_ids_do_not_give_away_other_ids():
    with Server(REPLY) as s:
        ids = [s.post("/v1/responses", {"input": "q"})["id"] for _ in range(20)]
        assert len({i[:12] for i in ids}) == 20, ids

if __name__ == "__main__":
    run(globals())
