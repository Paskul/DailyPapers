"""`paperwatch embedder install` / `status`: pinned downloads are verified, nothing partial is ever left, redirects stay
on the model source's hosts, and the command's egress policy allows only those hosts. Offline: the HTTP side is an
in-process fake (httpx.MockTransport)."""

from __future__ import annotations

import argparse
import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from conftest import build_in_process_app

from paperwatch.core.errors import PaperwatchError
from paperwatch.interfaces.cli.commands.embedder_command import run_embedder_command
from paperwatch.interfaces.cli.commands.init_command import describe_next_steps
from paperwatch.interfaces.cli.main import main, select_egress_policy_for_command
from paperwatch.models.embedding_model_installer import (
    DOWNLOAD_CHUNK_BYTES,
    MAXIMUM_REDIRECTS,
    EmbeddingModelInstallError,
    FileState,
    _require_allowed_https_url,
    describe_installed_files,
    install_pinned_model,
)
from paperwatch.models.embedding_model_registry import PINNED_EMBEDDING_MODELS, PinnedEmbeddingModel, PinnedModelFile

SOURCE_HOST = "models.example.org"
CDN_HOST = "cdn.example.org"
MODEL_BYTES = b"onnx-bytes-" * 5000
TOKENIZER_BYTES = b'{"tokenizer": true}'


def _pinned_test_model() -> PinnedEmbeddingModel:
    real_model = PINNED_EMBEDDING_MODELS["bge-base-en-v1.5"]
    return PinnedEmbeddingModel(
        name="test-model",
        source_repository=f"https://{SOURCE_HOST}/org/test-model",
        pinned_revision="a" * 40,
        allowed_download_hosts=(SOURCE_HOST,),
        allowed_download_host_suffixes=(".example.org",),
        onnx_model_file=PinnedModelFile("model.onnx", "onnx/model.onnx", hashlib.sha256(MODEL_BYTES).hexdigest()),
        tokenizer_file=PinnedModelFile("tokenizer.json", "tokenizer.json", hashlib.sha256(TOKENIZER_BYTES).hexdigest()),
        dimensions=real_model.dimensions,
        maximum_tokens=real_model.maximum_tokens,
        pooling=real_model.pooling,
        query_instruction="",
    )


class FakeModelSource:
    """Serves the test model's files; the model file is redirected to the CDN host like the real source does."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response] | None = None) -> None:
        self.requested_urls: list[str] = []
        self._handler = handler or self._serve_files

    def client(self) -> httpx.Client:
        def record_and_answer(request: httpx.Request) -> httpx.Response:
            self.requested_urls.append(str(request.url))
            response = self._handler(request)
            if response.is_stream_consumed:  # a response built from bytes: serve it as a stream, like a real one
                return httpx.Response(
                    response.status_code, headers=response.headers, stream=httpx.ByteStream(response.content)
                )
            return response

        return httpx.Client(transport=httpx.MockTransport(record_and_answer), follow_redirects=False)

    @staticmethod
    def _serve_files(request: httpx.Request) -> httpx.Response:
        if request.url.host == SOURCE_HOST and request.url.path.endswith("model.onnx"):
            return httpx.Response(302, headers={"location": f"https://{CDN_HOST}/blob/model.onnx?signature=abc"})
        if request.url.path.endswith("model.onnx"):
            return httpx.Response(200, content=MODEL_BYTES)
        return httpx.Response(200, content=TOKENIZER_BYTES)


def _files_in(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_a_correct_download_is_installed_and_verified(tmp_path):
    source = FakeModelSource()
    model_dir = tmp_path / "models" / "test-model"
    messages: list[str] = []
    outcomes = install_pinned_model(
        _pinned_test_model(), model_dir, client=source.client(), report_progress=messages.append
    )
    assert all(outcome.downloaded for outcome in outcomes)
    assert (model_dir / "model.onnx").read_bytes() == MODEL_BYTES
    assert _files_in(model_dir) == ["model.onnx", "tokenizer.json"]
    assert (model_dir / "model.onnx").stat().st_mode & 0o777 == 0o644
    assert [status.state for status in describe_installed_files(_pinned_test_model(), model_dir)] == [
        FileState.VERIFIED
    ] * 2
    assert any("%" in message for message in messages)


def test_a_wrong_hash_installs_nothing_and_leaves_no_temporary_file(tmp_path):
    def serve_altered_file(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * len(TOKENIZER_BYTES))

    model_dir = tmp_path / "model"
    with pytest.raises(EmbeddingModelInstallError, match="not the pinned"):
        install_pinned_model(_pinned_test_model(), model_dir, client=FakeModelSource(serve_altered_file).client())
    assert _files_in(model_dir) == []


def test_a_truncated_download_installs_nothing_and_leaves_no_temporary_file(tmp_path):
    def serve_cut_short(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-length": "100000"}, content=b"short")

    model_dir = tmp_path / "model"
    with pytest.raises(EmbeddingModelInstallError, match="cut short"):
        install_pinned_model(_pinned_test_model(), model_dir, client=FakeModelSource(serve_cut_short).client())
    assert _files_in(model_dir) == []


def test_an_interrupted_connection_installs_nothing_and_leaves_no_temporary_file(tmp_path):
    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadError("connection reset")

    def serve_broken_stream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=BrokenStream())

    model_dir = tmp_path / "model"
    with pytest.raises(EmbeddingModelInstallError, match="download failed"):
        install_pinned_model(_pinned_test_model(), model_dir, client=FakeModelSource(serve_broken_stream).client())
    assert _files_in(model_dir) == []


def test_a_redirect_to_a_host_that_is_not_allowed_is_refused_and_names_the_host(tmp_path):
    def redirect_elsewhere(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://evil.example.net/model.onnx"})

    source = FakeModelSource(redirect_elsewhere)
    model_dir = tmp_path / "model"
    with pytest.raises(EmbeddingModelInstallError, match="evil.example.net"):
        install_pinned_model(_pinned_test_model(), model_dir, client=source.client())
    assert len(source.requested_urls) == 1  # the refused host was never contacted
    assert _files_in(model_dir) == []


def test_a_redirect_to_plain_http_is_refused(tmp_path):
    def redirect_to_http(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": f"http://{CDN_HOST}/model.onnx"})

    with pytest.raises(EmbeddingModelInstallError, match="non-HTTPS"):
        install_pinned_model(_pinned_test_model(), tmp_path / "m", client=FakeModelSource(redirect_to_http).client())


def test_a_redirect_chain_longer_than_the_limit_is_refused(tmp_path):
    def redirect_forever(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": f"https://{CDN_HOST}/again"})

    source = FakeModelSource(redirect_forever)
    with pytest.raises(EmbeddingModelInstallError, match="more than 5 redirects"):
        install_pinned_model(_pinned_test_model(), tmp_path / "m", client=source.client())
    assert len(source.requested_urls) == MAXIMUM_REDIRECTS + 1


def test_a_relative_redirect_stays_on_the_same_allowed_host(tmp_path):
    hops: list[str] = []

    def relative_then_file(request: httpx.Request) -> httpx.Response:
        hops.append(request.url.path)
        if request.url.path.startswith("/api/"):
            return httpx.Response(200, content=TOKENIZER_BYTES if "tokenizer" in request.url.path else MODEL_BYTES)
        return httpx.Response(307, headers={"location": f"/api/cache{request.url.path}"})

    install_pinned_model(_pinned_test_model(), tmp_path / "m", client=FakeModelSource(relative_then_file).client())
    assert (tmp_path / "m" / "tokenizer.json").read_bytes() == TOKENIZER_BYTES


def test_a_second_run_downloads_nothing(tmp_path):
    model_dir = tmp_path / "model"
    install_pinned_model(_pinned_test_model(), model_dir, client=FakeModelSource().client())
    second_source = FakeModelSource()
    messages: list[str] = []
    outcomes = install_pinned_model(
        _pinned_test_model(), model_dir, client=second_source.client(), report_progress=messages.append
    )
    assert second_source.requested_urls == []
    assert not any(outcome.downloaded for outcome in outcomes)
    assert messages.count("model.onnx: already installed and verified") == 1


def test_a_damaged_file_is_replaced_and_a_good_one_is_kept(tmp_path):
    model_dir = tmp_path / "model"
    install_pinned_model(_pinned_test_model(), model_dir, client=FakeModelSource().client())
    (model_dir / "tokenizer.json").write_bytes(b"damaged")
    source = FakeModelSource()
    install_pinned_model(_pinned_test_model(), model_dir, client=source.client())
    assert (model_dir / "tokenizer.json").read_bytes() == TOKENIZER_BYTES
    assert [url for url in source.requested_urls if "model.onnx" in url] == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write into any directory")
def test_a_directory_that_is_not_writable_points_at_the_install_script(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model_dir.chmod(0o555)
    source = FakeModelSource()
    try:
        with pytest.raises(EmbeddingModelInstallError, match="not writable") as failure:
            install_pinned_model(_pinned_test_model(), model_dir, client=source.client())
    finally:
        model_dir.chmod(0o755)
    assert "deploy/install_embedding_model.sh" in (failure.value.operator_hint or "")
    assert source.requested_urls == []


def test_status_reports_each_file_without_any_network_access(tmp_path, capsys):
    app = build_in_process_app(tmp_path / "home", use_onnx_embedder=True)
    model_dir = app.config.embedding_model_dir
    pinned_model = PINNED_EMBEDDING_MODELS[app.config.screening.embedding_model]
    model_dir.mkdir(parents=True)
    (model_dir / pinned_model.tokenizer_file.file_name).write_bytes(b"not the pinned content")
    from paperwatch.security.egress_guard import build_no_network_policy, temporarily_armed_egress_policy

    with temporarily_armed_egress_policy(build_no_network_policy("embedder")):  # any socket would raise
        exit_code = run_embedder_command(app, argparse.Namespace(embedder_action="status"))
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "model.onnx: missing" in output
    assert "tokenizer.json: present, sha256 does NOT match" in output
    app.close()


@pytest.fixture
def in_process_main_without_arming(monkeypatch):
    """main() arms its policy for the life of the process (audit hooks cannot be removed), so tests call it unarmed;
    the policy itself is tested through select_egress_policy_for_command."""
    monkeypatch.setattr("paperwatch.interfaces.cli.main.arm_egress_policy_for_command", lambda *arguments: None)


def test_the_embedder_command_runs_end_to_end_with_a_registry_model(
    tmp_path, monkeypatch, capsys, in_process_main_without_arming
):
    test_model = _pinned_test_model()
    monkeypatch.setitem(PINNED_EMBEDDING_MODELS, test_model.name, test_model)
    source = FakeModelSource()
    monkeypatch.setattr("paperwatch.models.embedding_model_installer.build_download_client", source.client)
    home = tmp_path / "home"
    build_in_process_app(home).close()
    assert main(["--home", str(home), "embedder", "install", "--model", "test-model"]) == 0
    captured = capsys.readouterr()
    assert "installed and verified" in captured.out and "paperwatch --home" in captured.out and "doctor" in captured.out
    assert "model.onnx" in captured.err
    assert (home / "models" / "test-model" / "model.onnx").read_bytes() == MODEL_BYTES
    assert main(["--home", str(home), "embedder", "status", "--model", "test-model"]) == 0


def test_the_embedder_command_reports_a_refused_download_with_a_failure_exit_code(
    tmp_path, monkeypatch, capsys, in_process_main_without_arming
):
    test_model = _pinned_test_model()
    monkeypatch.setitem(PINNED_EMBEDDING_MODELS, test_model.name, test_model)
    refusing_source = FakeModelSource(
        lambda request: httpx.Response(302, headers={"location": "https://other.example/x"})
    )
    monkeypatch.setattr("paperwatch.models.embedding_model_installer.build_download_client", refusing_source.client)
    home = tmp_path / "home"
    build_in_process_app(home).close()
    assert (
        main(["--home", str(home), "embedder", "install", "--model", "test-model"])
        == EmbeddingModelInstallError.process_exit_code
    )
    assert "FAILED [screening]" in capsys.readouterr().err


def test_an_unknown_model_name_is_a_configuration_error(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    with pytest.raises(PaperwatchError, match="not a pinned model"):
        run_embedder_command(app, argparse.Namespace(embedder_action="install", model_name="nope"))
    app.close()


def test_the_embedder_policy_allows_only_the_pinned_models_source_hosts(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    policy = select_egress_policy_for_command("embedder", app.config)
    assert policy is not None
    allowed_hosts = {host for model in PINNED_EMBEDDING_MODELS.values() for host in model.allowed_download_hosts}
    allowed_suffixes = {
        suffix for model in PINNED_EMBEDDING_MODELS.values() for suffix in model.allowed_download_host_suffixes
    }
    assert policy.resolvable_host_names == allowed_hosts
    assert policy.resolvable_host_suffixes == allowed_suffixes
    for host in allowed_hosts | {"eu.aws.cdn.hf.co", "cas-bridge.xethub.hf.co"}:
        assert policy.refusal_reason_for_host_lookup(host) is None
    for other_host in ("export.arxiv.org", "api.openalex.org", "api.anthropic.com", "evil.example.net", "localhost"):
        assert policy.refusal_reason_for_host_lookup(other_host) is not None
    assert policy.refusal_reason_for_connection(("93.184.216.34", 443)) is None
    assert policy.refusal_reason_for_connection(("93.184.216.34", 80)) is not None
    assert policy.refusal_reason_for_connection(("127.0.0.1", 8080)) is not None
    assert policy.refusal_reason_for_connection(("10.0.0.5", 443)) is not None
    assert policy.refusal_reason_for_program("curl") is not None
    for other_command in ("work", "report", "doctor", "status"):
        other_policy = select_egress_policy_for_command(other_command, app.config)
        assert other_policy is not None
        assert not other_policy.resolvable_host_suffixes
        for host in allowed_hosts:
            assert other_policy.refusal_reason_for_host_lookup(host) is not None
        assert other_policy.refusal_reason_for_host_lookup("eu.aws.cdn.hf.co") is not None
    app.close()


def test_the_collector_policy_cannot_resolve_the_model_source(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    collector_policy = select_egress_policy_for_command("collect", app.config)
    assert collector_policy is not None
    assert collector_policy.refusal_reason_for_host_lookup("huggingface.co") is not None
    app.close()


def test_every_pinned_model_lists_its_source_host_and_only_https_sources():
    for pinned_model in PINNED_EMBEDDING_MODELS.values():
        assert pinned_model.source_repository.startswith("https://")
        source_host = pinned_model.source_repository.split("/")[2]
        assert source_host in pinned_model.allowed_download_hosts
        assert all(
            host == host.lower() and "/" not in host and ":" not in host for host in pinned_model.allowed_download_hosts
        )


def test_next_steps_list_the_install_command_only_when_the_model_is_missing():
    with_model_step = describe_next_steps(Path("/home/x"), embedding_model_missing=True)
    assert with_model_step.index("embedder install") < with_model_step.index(" doctor ")
    assert "embedder install" not in describe_next_steps(Path("/home/x"))


def test_the_doctor_hint_names_the_command_before_the_script(tmp_path):
    from paperwatch.interfaces.cli.commands.doctor_command import DEFAULT_FAILURE_HINTS
    from paperwatch.models.text_embedders import verify_pinned_model_files

    hint = DEFAULT_FAILURE_HINTS["screening"]
    assert hint.index("paperwatch embedder install") < hint.index("deploy/install_embedding_model.sh")
    with pytest.raises(PaperwatchError) as failure:
        verify_pinned_model_files(PINNED_EMBEDDING_MODELS["bge-base-en-v1.5"], tmp_path)
    operator_hint = failure.value.operator_hint or ""
    assert operator_hint.index("paperwatch embedder install") < operator_hint.index("deploy/install_embedding_model.sh")


REAL_MODEL = PINNED_EMBEDDING_MODELS["bge-base-en-v1.5"]
ALLOWED_REAL_HOSTS = ("huggingface.co", "us.aws.cdn.hf.co", "eu.aws.cdn.hf.co", "cas-bridge.xethub.hf.co")
REFUSED_HOSTS = ("evilhf.co", "hf.co.example.com", "huggingface.co.example.com", "example.com", "hf.co")


def test_the_host_rule_allows_the_source_and_hosts_below_hf_co_and_refuses_look_alikes():
    for host in ALLOWED_REAL_HOSTS:
        assert REAL_MODEL.allows_download_host(host)
    for host in REFUSED_HOSTS:
        assert not REAL_MODEL.allows_download_host(host)


def test_the_installer_follows_a_redirect_to_a_regional_delivery_host_and_refuses_look_alikes(tmp_path):
    for host in ALLOWED_REAL_HOSTS[1:]:
        _require_allowed_https_url(f"https://{host}/file", REAL_MODEL)
    for host in REFUSED_HOSTS:
        with pytest.raises(EmbeddingModelInstallError, match=host):
            _require_allowed_https_url(f"https://{host}/file", REAL_MODEL)


def test_the_embedder_policy_resolves_regional_delivery_hosts_and_refuses_look_alikes(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    policy = select_egress_policy_for_command("embedder", app.config)
    assert policy is not None
    for host in ALLOWED_REAL_HOSTS:
        assert policy.refusal_reason_for_host_lookup(host) is None
    for host in REFUSED_HOSTS:
        assert policy.refusal_reason_for_host_lookup(host) is not None
    app.close()


def test_a_host_suffix_needs_a_leading_dot_and_two_labels():
    from paperwatch.security.egress_guard import EgressPolicy

    for bad_suffix in ("hf.co", ".co", ".", "..hf.co", ""):
        with pytest.raises(ValueError):
            EgressPolicy(component_label="x", resolvable_host_suffixes=frozenset({bad_suffix}))
    EgressPolicy(component_label="x", resolvable_host_suffixes=frozenset({".hf.co"}))


def test_a_declared_length_over_the_limit_is_refused_before_the_body_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr("paperwatch.models.embedding_model_installer.MAXIMUM_DOWNLOAD_BYTES", 1000)
    reads: list[int] = []

    class CountingStream(httpx.SyncByteStream):
        def __iter__(self):
            reads.append(1)
            yield b"x"

    def declare_huge(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-length": "5000"}, stream=CountingStream())

    model_dir = tmp_path / "model"
    with pytest.raises(EmbeddingModelInstallError, match="over the limit"):
        install_pinned_model(_pinned_test_model(), model_dir, client=FakeModelSource(declare_huge).client())
    assert reads == [] and _files_in(model_dir) == []


def test_a_body_that_runs_over_the_limit_without_declaring_it_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr("paperwatch.models.embedding_model_installer.MAXIMUM_DOWNLOAD_BYTES", 1000)
    sent_chunks: list[int] = []

    class EndlessStream(httpx.SyncByteStream):
        def __iter__(self):
            while True:
                sent_chunks.append(1)
                yield b"x" * 600

    model_dir = tmp_path / "model"
    with pytest.raises(EmbeddingModelInstallError, match="over the limit"):
        install_pinned_model(
            _pinned_test_model(),
            model_dir,
            client=FakeModelSource(lambda request: httpx.Response(200, stream=EndlessStream())).client(),
        )
    assert len(sent_chunks) * 600 <= DOWNLOAD_CHUNK_BYTES + 600  # stopped within one read chunk
    assert _files_in(model_dir) == []
