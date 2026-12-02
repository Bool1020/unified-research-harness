# Provider compatibility

The model boundary has dependency-free adapters for both OpenAI-compatible
Chat Completions and the OpenAI Responses API. Chat requests are suitable for
vLLM, SGLang, and compatible gateways; Responses requests preserve encrypted
reasoning items for stateless GPT continuation.

| Capability | Chat-compatible | vLLM | SGLang | OpenAI Responses |
|---|---:|---:|---:|---:|
| native function calls | expected | expected | expected | supported |
| parallel calls | supported | supported | supported | supported |
| plaintext `reasoning_content` | preserved | preserved | preserved | not exposed |
| encrypted reasoning replay | no | no | no | supported |
| per-call `reasoning_tokens` | when reported | when reported | when reported | supported |
| provider `extra_body` fields | supported | supported | supported | supported |

Automated tests use a fake provider to verify request fidelity, both reasoning
field variants, parallel calls, retries, and compaction. Live compatibility is
endpoint/model dependent and must be qualified before a production run; this
repository does not claim live-provider certification without credentials and
a named model deployment.

Recommended qualification sequence:

1. run a direct-answer request and compare captured HTTP input to `llm_call`;
2. force one and then multiple native tool calls;
3. verify every tool ID has exactly one result;
4. enable the model's reasoning option and inspect every response event;
5. lower `compact_trigger_tokens` and verify the revision boundary;
6. run a 1,000-query batch, interrupt it once, resume, and validate/export it.
