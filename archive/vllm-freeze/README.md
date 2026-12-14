# Archived: the freeze of research replies

`YieldingScheduler` (`scheduler.py`) froze a research reply between two tokens
while a person's request was generating; `freeze.py` was the registry through
which the scheduler told the logits processor to park and restore the reply's
state. The box never ran it: since December 2026 a person goes first by the
engine's spare slots and vLLM's priority queue (see
`deployments/qr-server/README.md`). The code and its tests are kept here, not
installed and not tested, for reference. They target vLLM 0.24.x and imported
`qr_sampler.engines.vllm.freeze`; moving them back means restoring that module
path and the adapter's parking (see the git history of
`src/qr_sampler/engines/vllm/adapter.py` before this move).
