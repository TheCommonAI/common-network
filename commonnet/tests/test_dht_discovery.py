import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from commonnet.node import Node, Hardware, build_parser, direct_config
from commonnet.dht import DhtNode
from commonnet.mesh.manifest import Manifest
from commonnet.mesh.records import Identity

def make_node(**kwargs):
    manifest = Manifest.from_dict({"id":"test-dht-primary","model":{"name":"Toy","num_layers":4,"repos":{}},
                                   "boundaries":[0,2,4],"gib_per_layer":{"stub":1.0}})
    return Node(manifest, [], Identity.generate(), Hardware("stub",2.0,"test"),
                stub=True, gateway="https://directory.example", **kwargs)

class DiscoveryTests(unittest.TestCase):
    def test_tunneled_node_starts_dht_with_explicit_bootstrap(self):
        n=make_node(dht_bootstrap=["bootstrap.example:7472"],dht_port=7473)
        dht=Mock(address=("0.0.0.0",7473))
        dht.find_peers.return_value=[]
        with patch("commonnet.dht.DhtNode",return_value=dht) as constructor, patch("commonnet.dht.load_bootstrap",return_value=[]):
            n._ensure_dht()
            n._ensure_dht()
        constructor.assert_called_once()
        self.assertEqual(constructor.call_args.kwargs["bootstrap"],[("bootstrap.example",7472)])
        self.assertEqual(constructor.call_args.kwargs["bind"],("0.0.0.0",7473))
        dht.start.assert_called_once()

    def test_dht_only_never_announces_to_directory_or_uses_dialback(self):
        n=make_node(directory_fallback=False)
        n.state="up"
        n.dht=Mock()
        n.dht.dial_back.return_value=True
        record={"url":"https://peer.example"}
        with patch.object(n,"_announce_to_directory") as announce, patch("commonnet.mesh.directory.fetch") as fetch, patch("commonnet.mesh.directory.check") as check:
            n._announce(record)
            n._learn_directory()
            self.assertFalse(n._needs_directory())
            self.assertTrue(n._dial_back(None)("203.0.113.1",7471))
            announce.assert_not_called()
            fetch.assert_not_called()
            check.assert_not_called()
        n.dht.announce.assert_called_once_with(record)

    def test_announcement_order(self):
        n=make_node(dht_bootstrap=["bootstrap.example:7472"])
        n.state="up"
        events=[]
        n.dht=Mock()
        n.dht.announce.side_effect=lambda r:events.append("dht")
        with patch.object(n,"_announce_to_directory",side_effect=lambda r:events.append("legacy")):
            n._announce({"url":"https://peer.example"})
        self.assertEqual(events,["dht","legacy"])

    def test_bootstrap_allowed_without_direct(self):
        args=build_parser().parse_args(["--network","bonsai-27b","--bootstrap","bootstrap.example:7472","--dht-port","7473","--dht-only","--no-rtc"])
        self.assertIsNone(direct_config(args))
        self.assertTrue(args.dht_only)
        args.auto_direct=True
        self.assertEqual(direct_config(args).dht_port,7473)

    def test_dns_bootstrap_matches_numeric_reply_address(self):
        n=DhtNode(Identity.generate(),bootstrap=[("bootstrap.example",7472)])
        n._sock=Mock()
        n._sock.getsockname.return_value=("0.0.0.0",7473)
        with patch("socket.getaddrinfo",return_value=[(2,2,17,"",("203.0.113.1",7472))]), patch.object(n,"_rpc_many") as rpc:
            n.bootstrap()
        self.assertEqual(rpc.call_args.args[0],[(("203.0.113.1",7472),None,{"t":"ping"})])

    def test_dht_start_failure_retries(self):
        n=make_node(dht_bootstrap=["bootstrap.example:7472"])
        with patch.object(n,"_start_dht",side_effect=OSError("offline")) as start:
            n._ensure_dht()
            n._ensure_dht()
        self.assertEqual(start.call_count,2)
        self.assertIsNone(n.dht)

if __name__=="__main__": unittest.main()
