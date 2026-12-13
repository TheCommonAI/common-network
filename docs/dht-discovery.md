# DHT-first discovery

All model peers (direct, WebRTC and HTTP/tunnel) use the signed, model-keyed
Kademlia DHT. It is independent of the inference transport. Railway directory
lookups are only used when discovery is incomplete; compatibility announcements
remain enabled during rollout so older versions can still discover upgraded
peers. This is separate from waitlist, statistics and account services.

To disable Railway discovery and reachability checks:

    common join --dht-only --bootstrap BOOTSTRAP_HOST:7472 --model bonsai-27b

Replace BOOTSTRAP_HOST with a real reachable IPv4 or DNS address. Repeat
--bootstrap for redundancy. It works with --no-direct, too. The flags are
preserved in the background service. The public waitlist remains unchanged.

## Bootstrap infrastructure (required for automatic discovery without Railway)

A DHT cannot discover an arbitrary initial peer without a reachable contact.
The checked-in commonnet/networks/bootstrap.json must contain real public UDP
endpoints, preferably from at least two independent operators. Do not point it
at a web-only tunnel or invent an address.

On a public machine with inbound UDP 7472 available, clone this repository
into /opt/common-dht/repo, create a Python virtual environment at
/opt/common-dht/venv, and install cryptography. In the repo run:

    /opt/common-dht/venv/bin/python -m commonnet.dht --bind 0.0.0.0:7472 --identity /var/lib/common-dht/identity.key

The included systemd unit is optional. A bootstrap node stores signed records
for all model networks; it does not need a GPU or a model. Each bootstrap
should also have at least one other contact in COMMONNET_DHT_BOOTSTRAP.
Verify a public host from a separate internet connection using the DHT CLI before
adding it to the shipped list. On hosts behind NAT, forward the UDP port and
verify the public address; a Cloudflare HTTP tunnel does not expose UDP.

Until a real address is provisioned, people can still use an explicit peer
HTTPS seed, and legacy directory fallback remains enabled by default.
