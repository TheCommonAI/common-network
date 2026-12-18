# Iroh peer transport

Normal layer-network joins now use Iroh by default. Common publishes its signed
layer/window record with an `iroh://<64-hex-public-key>` address. A deterministic,
domain-separated transport secret is derived from the existing persistent node
identity. Inference, token verification, activation codecs, failover, and gossip
continue to use the existing Common RPC protocol. QUIC streams are encrypted,
and Iroh automatically attempts a direct route or uses its relay infrastructure.

The default rendezvous directory is https://common-dev-discovery.onrender.com;
set COMMONNET_GATEWAY to override it, or to off to disable it. The directory
is not an inference relay. Explicit Iroh seeds work independently of the Common directory
(`join --network iroh://<peer-key>` with a reachable peer). Iroh's N0 preset
still uses Iroh's address lookup and relays; this is not infrastructure-free.
DHT discovery remains separate from Iroh transport; normal nodes still use configured DHT bootstrap contacts.

The old Cloudflare path is explicitly available with `join --no-direct` (install
cloudflared separately if needed); `join --direct` remains the old TLS/DHT path.
The first normal join installs the pinned Iroh Python wheel into its own runtime.
The native wheels currently cover Apple silicon, Windows x64, and Linux x64/ARM64.
No Cloudflare installation is required for Iroh.

## Validation

Run the offline adapter tests (the Iroh runtime is mocked, but the real RPC
dispatcher, bearer authentication, peer record and client are exercised):

    python -m unittest commonnet.tests.test_iroh_transport

On two internet-capable platforms, install iroh==1.2.0 and run:

    COMMON_TEST_IROH_LIVE=1 python -m unittest commonnet.tests.test_iroh_transport

That starts distinct native endpoints in two processes; then test across separate
networks and measure direct versus relayed hop RTT, prefill, and tokens/sec.
The transport must not be considered production-validated until those tests pass.

Browser guest links or explicit legacy tunnels still require cloudflared (install separately).
