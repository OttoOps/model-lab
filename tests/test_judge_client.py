from model_lab.rlm import judge_client


class _FakeMsg:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMsg(content)


class _FakeResp:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return _FakeResp(self.content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content):
        self.chat = _FakeChat(content)


def test_make_judge_fn_uses_confirmed_wiring_and_parses_verdict():
    client = _FakeClient("VERDICT: YES")
    jf = judge_client.make_judge_fn(client=client, wait_for_load=False)
    verdict = jf("what is the limit?", "90 days", "ninety days")
    assert verdict is True
    kw = client.chat.completions.kwargs
    assert kw["model"] == judge_client.JUDGE_MODEL
    assert kw["max_tokens"] == 2048
    assert kw["temperature"] == 0
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


def test_make_judge_fn_parses_no():
    client = _FakeClient("reasoning... VERDICT: NO")
    jf = judge_client.make_judge_fn(client=client, wait_for_load=False)
    assert jf("q", "ref", "ans") is False
