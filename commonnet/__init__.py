"""Common Network: a simplified Petals-style split of a Qwen3 model across block servers.

A model is cut into contiguous decoder-layer ranges. Each range is served by a
block (commonnet.block.BlockRange) that keeps a KV cache per session. A client
(commonnet.client.Client) holds the embedding, the final norm and the head, and
chains the blocks for every token.
"""


__version__ = "0.5.2"

__all__ = ["BlockRange", "BlockEndpoint", "Client", "LocalTransport", "Transport"]


def __getattr__(name):
    # Bootstrap-only nodes must not import the model runtimes or torch.
    if name == "BlockRange":
        from commonnet.block import BlockRange
        return BlockRange
    if name in ("BlockEndpoint", "Client", "LocalTransport", "Transport"):
        from commonnet import client
        return getattr(client, name)
    raise AttributeError(name)
