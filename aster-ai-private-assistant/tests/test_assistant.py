from unittest.mock import Mock

import requests

from src import assistant


def test_check_ollama_success(monkeypatch):
    response = Mock()
    response.raise_for_status.return_value = None
    monkeypatch.setattr(assistant.requests, "get", Mock(return_value=response))
    available, message = assistant.check_ollama("http://localhost:11434")
    assert available is True
    assert "running" in message.lower()


def test_check_ollama_unavailable(monkeypatch):
    monkeypatch.setattr(
        assistant.requests, "get",
        Mock(side_effect=requests.ConnectionError("offline")),
    )
    available, message = assistant.check_ollama("http://localhost:11434")
    assert available is False
    assert "cannot connect" in message.lower()


def test_list_models(monkeypatch):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"models": [{"name": "llama3.2:1b"}]}
    monkeypatch.setattr(assistant.requests, "get", Mock(return_value=response))
    assert assistant.list_models("http://localhost:11434") == ["llama3.2:1b"]


def test_answer_question_uses_local_chat_endpoint(monkeypatch):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"content": "A local answer."}}
    post = Mock(return_value=response)
    monkeypatch.setattr(assistant.requests, "post", post)

    result = assistant.answer_question(
        "Explain a process", model="llama3.2:1b",
        base_url="http://localhost:11434",
    )
    assert result["answer"] == "A local answer."
    assert result["error"] is None
    assert post.call_args.args[0] == "http://localhost:11434/api/chat"
    assert post.call_args.kwargs["json"]["stream"] is False


def test_answer_question_handles_connection_error(monkeypatch):
    monkeypatch.setattr(
        assistant.requests, "post",
        Mock(side_effect=requests.ConnectionError("offline")),
    )
    result = assistant.answer_question("Hello", base_url="http://localhost:11434")
    assert "cannot reach Ollama" in result["answer"]
    assert result["error"]
