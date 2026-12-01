# SPDX-License-Identifier: Apache-2.0
"""V1 pull/layerwise PD output parity and cache reuse on two or four NPUs."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e import conftest as pd_utils
from tests.e2e.conftest import DisaggPDProxy, RemotePDServer, wait_until_npu_memory_free

MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    "The capital of France is",
    "用一句话解释什么是缓存。",
    "def fibonacci(n):\n    ",
    "Caching stores previous computation. " * 80 + "Summarize:",
]
pytestmark = pytest.mark.e2e_model(MODEL)


def _complete(port: int, model: str, prompt: str) -> tuple[str, str]:
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            f"http://127.0.0.1:{port}/v1/completions",
            json={
                "model": model,
                "prompt": prompt,
                "temperature": 0,
                "seed": 0,
                "max_tokens": 32,
                "ignore_eos": True,
            },
            timeout=180,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        assert choice["text"], "empty completion"
        return choice["text"], choice["finish_reason"]


@pytest.mark.parametrize(
    "connector,tp_size",
    [("MooncakeConnectorV1", 1), ("MooncakeConnectorV1", 2), ("MooncakeLayerwiseConnector", 1)],
    ids=["pull-tp1", "pull-tp2", "layerwise-tp1"],
)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="prefix_caching,batch_invariant",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A2",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_mooncake_v1_output_parity(connector, tp_size, monkeypatch):
    model = maybe_model_redirect(MODEL)
    p_port, d_port, proxy_port = get_open_port(), get_open_port(), get_open_port()
    if connector == "MooncakeLayerwiseConnector":
        monkeypatch.setattr(
            pd_utils,
            "DISAGG_PD_PROXY_SCRIPT",
            pd_utils.DISAGG_PD_PROXY_SCRIPT.with_name("load_balance_proxy_layerwise_server_example.py"),
        )
    servers = []
    for port, role, kv_port in ((p_port, "kv_producer", 26770), (d_port, "kv_consumer", 26970)):
        servers.append(
            [
                model,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--tensor-parallel-size",
                str(tp_size),
                "--max-model-len",
                "2048",
                "--max-num-batched-tokens",
                "2048",
                "--max-num-seqs",
                "8",
                "--gpu-memory-utilization",
                "0.25",
                "--enable-prefix-caching",
                "--compilation-config",
                '{"cudagraph_mode":"NONE"}',
                "--additional-config",
                '{"ascend_compilation_config":{"fuse_norm_quant":false}}',
                "--kv-transfer-config",
                json.dumps(
                    {
                        "kv_connector": connector,
                        "kv_role": role,
                        "kv_port": kv_port,
                        "kv_connector_extra_config": {
                            "use_ascend_direct": True,
                            "prefill": {"dp_size": 1, "tp_size": tp_size},
                            "decode": {"dp_size": 1, "tp_size": tp_size},
                        },
                    }
                ),
            ]
        )
    with (
        RemotePDServer(servers, env_dict={"VLLM_BATCH_INVARIANT": "1", "HCCL_BUFFSIZE": "1024"}),
        DisaggPDProxy(proxy_port, [p_port], [d_port]),
    ):
        # Ordinary inference on P supplies the reference without a third model.
        expected = [_complete(p_port, model, prompt) for prompt in PROMPTS]
        assert [_complete(proxy_port, model, prompt) for prompt in PROMPTS] == expected
        # Repeat prompts concurrently to exercise cached blocks and request isolation.
        with ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
            actual = list(pool.map(lambda prompt: _complete(proxy_port, model, prompt), PROMPTS))
        assert actual == expected
        with requests.Session() as session:
            session.trust_env = False
            metrics = session.get(f"http://127.0.0.1:{d_port}/metrics", timeout=10)
            metrics.raise_for_status()
        hits = [
            float(line.rsplit(" ", 1)[1])
            for line in metrics.text.splitlines()
            if line.startswith("vllm:external_prefix_cache_hits_total{")
        ]
        assert hits and sum(hits) > 0, "decode completed without any external KV cache hits"
