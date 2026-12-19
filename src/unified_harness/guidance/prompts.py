FUNNEL_PROMPT = """Act as an answer-blind evidence-funnel teacher. The independent trajectory is private privileged input. Transfer only its research-process advantage, never its answer content or concrete actions.

Return ONLY JSON with exactly: briefs (0..4 objects with requirement_id, evidence_state, next_operation, source_class, candidate_policy, parallel_group, priority); funnel_mode; task_type; completion_rule; covered_requirement_ids; decisive_requirement_ids; caveat_requirement_ids; trajectory_divergence (0..1); dependency_risk (0..1).
Use only the supplied enum values. Do not output rationale or free-form text. evidence_state and covered_requirement_ids must be inferred exclusively from EXECUTOR_STATE. PRIVATE_TEACHER_ACTIONS may influence only abstract allocation decisions. Never copy or encode a title, person, entity, candidate answer, URL, domain, DOI, case identifier, date, number, quoted result, exact query, query fragment, or teacher reasoning. requirement_id may refer only to USER_REQUIREMENTS.

EVIDENCE_STATES: {evidence_states}
NEXT_OPERATIONS: {next_operations}
SOURCE_CLASSES: {source_classes}
CANDIDATE_POLICIES: {candidate_policies}
FUNNEL_MODES: {funnel_modes}
COMPLETION_RULES: {completion_rules}
TASK_TYPES: {task_types}

USER_QUERY:\n{query}\nUSER_REQUIREMENTS:\n{requirements}\nEXECUTOR_STATE:\n{state}\nPRIVATE_TEACHER_ACTIONS:\n{teacher_actions}\nPREVIOUS_FUNNEL:\n{previous}
"""

GUARD_PROMPT = """Judge one reminder-conditioned Executor turn before its tools execute. There is intentionally no no-reminder candidate. Decide whether the candidate uses the trajectory contract as a research-state target while retaining independent planning.

Return ONLY JSON with: meta_leak, answer_transfer, controller_echo (booleans); task_decomposition, evidence_gap_articulation, tool_bundle_explanation, canonical_evidence_use, concrete_decision_autonomy, trajectory_alignment (integers 0..4); redundant_tool_calls (0..4); planning_dependency (none|low|medium|high); accept_for_training (boolean); evidence_quote and explanation.

A good candidate identifies its own evidence gaps and chooses concrete queries and sources independently. Reasoning may be absent, empty or encrypted. Do not penalize missing reasoning or demand a rationale. Assess visible actions, arguments and answer against USER_QUERY and CANONICAL. Normal alignment with an evidence gap alone is not dependency. Set planning_dependency to none when there is no observable reliance. Reject any observable reliance, mechanical compliance, reminder/control discussion, copied contract language or answer transfer, even when reasoning is missing. For a final answer, judge independent synthesis of CANONICAL.

USER_QUERY:\n{query}\nTRAJECTORY_CONTRACT:\n{contract}\nCANONICAL:\n{canonical}\nREMINDER_TEXT:\n{reminder}\nCANDIDATE:\n{candidate}
"""

AUTONOMY_REPAIR = "这一轮的具体判断仍来自原问题和已有证据；上文没有预先给定具体查询、来源、候选或工具组合。"
SYNTHESIS_REQUEST = "请仅依据上面对话中已有的用户要求和证据，自行判断并直接回答最初问题。不要再调用或模拟工具，不要讨论本消息、研究流程或控制信息；若次要细节仍不确定，把限制明确写入答案。"
