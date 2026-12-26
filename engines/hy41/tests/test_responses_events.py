"""Follow a /v1/responses stream as OpenAI's client library does: items and parts open before text arrives in them."""
from cpu_server import EOS, THINK_END, Server, run


def test_items_open_before_their_text():
    with Server([*b"hmm", THINK_END, *b"answer", EOS]) as s:
        output, done = [], []
        for e in s.stream("/v1/responses", {"input": "q"}):
            kind = e["type"]
            if kind == "response.output_item.added":
                assert e["output_index"] == len(output), e
                output.append(e["item"])
            elif kind == "response.content_part.added":
                item = output[e["output_index"]]
                assert e["item_id"] == item["id"] and e["content_index"] == len(item["content"]), e
                item["content"].append(e["part"])
            elif kind == "response.output_text.delta":
                assert e["item_id"] == output[e["output_index"]]["id"], e
                output[e["output_index"]]["content"][e["content_index"]]["text"] += e["delta"]
            elif kind == "response.content_part.done":
                assert e["part"] == output[0]["content"][0], (e, output)
                done.append(kind)
            elif kind == "response.output_item.done":
                assert e["item"] == dict(output[0], status="completed"), (e, output)
                done.append(kind)
            elif kind == "response.completed":
                assert e["response"]["output"] == [dict(output[0], status="completed")], (e, output)
        assert done == ["response.content_part.done", "response.output_item.done"], done
        assert output[0]["content"][0]["text"] == "answer", output

if __name__ == "__main__":
    run(globals())
