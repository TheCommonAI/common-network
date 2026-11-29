# Adelaide installation waitlist

The website waitlist installer counts a completed Common installation once. The
CLI uses the same persistent random ID at
`~/.common-network/waitlist-installation-id`, so reinstalling does not add to the
counter. The website passes a one-use ticket to the ordinary installer using
`COMMON_WAITLIST_TICKET`; after setup completes, the installer runs native CLI
registration. Tickets are not saved in CLI state.

Commands:

```
common waitlist join       # register this installed CLI, or retry registration
common waitlist            # current total and launch state
common waitlist --json     # machine-readable state
common waitlist --watch    # check every 15 seconds until 40 installations
```

Registration is limited to the Adelaide launch area by the server's connection
location. Normal `common join` automatically enrols an eligible Adelaide installation.
Users outside Adelaide continue through the normal join flow. No email or GPS permission is requested.

For enrolled installations, `common join`, `common serve`, network chat, and the
interactive session stay on the waitlist before 40 installations. The background service is installed immediately. Its worker checks launch every
30 seconds, retries connection failures with backoff, and starts serving
automatically at 40. Model downloads begin only after launch. `common status` shows the
waitlist while it is closed. Hardware checks, help, uninstall controls, leaving a
node, and explicit local-only chat remain available.

Once the server reports 40 or more installations, the CLI remembers that launch
has opened and `common join` works normally. A later website outage does not
relock an installation that has already observed launch. Before launch, an outage
or invalid response never opens the gate. Run `common join` once to install the waiting service. It starts at login,
continues checking after wake, and automatically starts contributing at launch.
`common leave` removes the service and cancels its wait. An installed computer still needs to be
online and serving for the shared model to be usable.

This is a launch experience in enrolled CLI clients, not cryptographic admission
control for the peer network. Older/non-enrolled clients, direct Python launchers,
and edited local state can bypass it. Existing background nodes are not stopped.
The count is cumulative self-reported installations, not verified unique humans
or a live count of machines serving the model.

Verification:

```
python3 -m unittest discover -s common -p test_waitlist.py
python3 -m unittest discover -s common -p test_background_join.py
python3 -m unittest discover -s common -p test_launcher_update.py
```

All registration tests use isolated files and mocked transport. No test
installations are added to the production counter.

## Regional launch and automatic background operation

Each country has an independent 40-installation threshold. The USA is split by
state; Adelaide remains its own featured 50 km area, separate from the rest of
Australia. The server assigns the region from connection geolocation. Reinstalls
retain their original registration region and never create a second row.

`common join` installs the native login service immediately after enrolment.
The service waits without loading models, checks every 30 seconds, retries
network errors with backoff up to five minutes, and starts serving automatically
when its own region reaches 40. Existing launchd / user-systemd / Windows Task
Scheduler startup and crash recovery remain in use. A sleeping laptop cannot
serve; it resumes operation when awake, signed in and connected.

If the pre-launch ledger is reset, the service detects a missing server-side
registration and retries enrolment with its existing installation ID. Repeated
or simultaneous retries remain one installation. This counts installations,
not verified people; separate machines or deliberately regenerated IDs can
still represent one person. Credits/API admission are deferred work.
