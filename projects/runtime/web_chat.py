#!/usr/bin/env python3
"""Browser chat and human-operated experience console for a G1 individual."""
from __future__ import annotations

import argparse
import secrets
import time
import warnings
from pathlib import Path

from conversation import ConversationEngine, ConversationStore
from individual import IndividualStore
from inference import TransformersBackend
from judgment import JudgmentStore
from measurement import append_route_measurement


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="G1 browser runtime")
    parser.add_argument("--store", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--base-revision", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--lineage", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--history-turns", type=int, default=12)
    parser.add_argument("--experience-assist", action="store_true",
                        help="Use only reviewed experiences approved for the exact current message")
    parser.add_argument("--share", action="store_true",
                        help="Expose the Gradio server publicly; disabled by default")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--task-class", default=None,
                        help="Optional caller-declared class for offline route cost analysis")
    parser.add_argument("--auth-username", default="g1")
    parser.add_argument("--auth-password", default=None,
                        help="Optional UI password; a random one is generated when --share is enabled")
    return parser


def make_respond(
    conversations, backend, individual, judgments=None,
    max_new_tokens=256, history_turns=12,
    route_measurements_path=None, task_class=None,
):
    """Create a Gradio-compatible callback with a persistent per-browser session."""
    def lifecycle_token():
        state = individual.state()
        return state["state_version"] if state["lifecycle"] == "running" else None

    def respond(message, history, session_id):
        if not message or not message.strip():
            return "", session_id
        if session_id is None:
            session_id = conversations.new_session()
        provider = ((lambda task: judgments.authorized_candidates(task, task, 3))
                    if judgments is not None else None)
        engine = ConversationEngine(
            conversations, backend, history_turns,
            lifecycle_token=lifecycle_token, commit_guard=individual.commit_guard,
            experience_provider=provider)
        started = time.perf_counter()
        answer = engine.reply(session_id, message, max_new_tokens)
        if route_measurements_path is not None and isinstance(task_class, str) and task_class.strip():
            try:
                turn = conversations.turns(session_id)[-1]
                metrics = getattr(backend, "last_metrics", {})
                append_route_measurement(
                    route_measurements_path,
                    route=(
                        "experience_assisted_generation"
                        if judgments is not None else "reasoning_only_generation"
                    ),
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    task_class=task_class,
                    task_id=turn.get("turn_id"),
                    metadata={
                        "backend": backend.backend_name,
                        "base_model": getattr(backend, "base_model", None),
                        "base_revision": getattr(backend, "resolved_base_revision", None),
                        "adapter_enabled": bool(getattr(backend, "adapter_path", None)),
                        "adapter_fingerprint": getattr(backend, "adapter_fingerprint", None),
                        "compute_dtype": metrics.get("compute_dtype"),
                        "generation_seconds": metrics.get("generation_seconds"),
                        "prompt_tokens": metrics.get("prompt_tokens"),
                        "completion_tokens": metrics.get("completion_tokens"),
                        "device": metrics.get("device"),
                        "experience_records_used": len(engine.last_experience_ids),
                        "retrieval_seconds": engine.last_retrieval_seconds,
                    },
                )
            except (OSError, ValueError, IndexError) as exc:
                warnings.warn(f"Could not append route measurement: {exc}", RuntimeWarning)
        return answer, session_id

    return respond


def experience_view(individual, judgments):
    active_ids = {row["experience_id"] for row in individual.experiences()}
    latest_reviews = {}
    latest_assessments = {}
    for row in judgments.reviews():
        latest_reviews[row["experience_id"]] = row
    for row in judgments.assessments():
        latest_assessments[row["experience_id"]] = row
    result = []
    for record in individual.experiences(include_inactive=True):
        experience_id = record["experience_id"]
        result.append({
            **record,
            "runtime_status": "active" if experience_id in active_ids else "inactive",
            "latest_review": latest_reviews.get(experience_id),
            "latest_applicability": latest_assessments.get(experience_id),
        })
    return result


def main() -> int:
    import gradio as gr

    args = build_parser().parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be at least 1")
    if args.history_turns < 1:
        raise ValueError("--history-turns must be at least 1")
    if args.task_class is not None and not args.task_class.strip():
        raise ValueError("--task-class must be non-empty when provided")
    if not 1 <= args.server_port <= 65535:
        raise ValueError("--server-port must be between 1 and 65535")

    root = Path(args.store)
    individual = IndividualStore(root)
    identity = individual.identity()
    if individual.state()["lifecycle"] != "running":
        raise RuntimeError("Individual is paused. Resume it before starting the web chat.")

    # Load model weights once per server process.
    backend = TransformersBackend(
        args.base_model, args.adapter,
        base_revision=args.base_revision, lineage_path=args.lineage)
    conversations = ConversationStore(root)
    judgments = JudgmentStore(root)
    route_measurements_path = root / "metrics" / "route_measurements.jsonl"
    respond = make_respond(
        conversations, backend, individual,
        judgments if args.experience_assist else None,
        max_new_tokens=args.max_new_tokens, history_turns=args.history_turns,
        route_measurements_path=route_measurements_path, task_class=args.task_class)

    def refresh_memories():
        return experience_view(individual, judgments)

    def save_memory(context, claim, evidence, outcome, scope, failure, confidence, source, kind):
        fields = [context, claim, evidence, outcome, scope, failure, source]
        if not all(isinstance(value, str) and value.strip() for value in fields):
            raise gr.Error("请完整填写经验内容、适用范围、失败条件和来源。")
        record = individual.remember(
            context=context.strip(), claim=claim.strip(), evidence=evidence.strip(),
            outcome=outcome.strip(), scope=scope.strip(),
            failure_condition=failure.strip(), confidence=float(confidence),
            source=source.strip(), experience_kind=kind)
        return "已保存为待审核经验；不会自动注入模型。ID: " + record["experience_id"], refresh_memories()

    def set_memory_status(experience_id, active):
        if not experience_id or not experience_id.strip():
            raise gr.Error("请输入经验 ID。")
        result = individual.set_experience_active(experience_id.strip(), active)
        return ("状态未变化。" if not result.get("changed") else "经验状态已更新。"), refresh_memories()

    def review_memory(experience_id, reviewer, decision, rationale):
        if not all([experience_id.strip(), reviewer.strip(), rationale.strip()]):
            raise gr.Error("请填写经验 ID、审核者和理由。")
        judgments.review(experience_id.strip(), reviewer.strip(), decision, rationale.strip())
        return "审核已记录。", refresh_memories()

    def assess_memory(experience_id, assessor, task_context, scope_check, failure_check, rationale):
        if not all([experience_id.strip(), assessor.strip(), task_context.strip(), rationale.strip()]):
            raise gr.Error("请填写经验 ID、评估者、精确任务文本和理由。")
        row = judgments.assess_applicability(
            experience_id.strip(), assessor.strip(), task_context,
            scope_check, failure_check, rationale.strip())
        return "适用性评估已记录：" + row["decision"], refresh_memories()

    with gr.Blocks(title=f"{identity['name']} · G1") as demo:
        gr.Markdown(
            f"# {identity['name']}\n"
            "G1 个人运行时 · 对话与长期经验分开保存。\n\n"
            f"- Base model: {args.base_model}\n"
            f"- Adapter: {'enabled' if args.adapter else 'disabled'}\n"
            f"- Reviewed experience injection: {'enabled' if args.experience_assist else 'disabled'}"
        )
        with gr.Tab("对话"):
            gr.Markdown("普通对话只进入会话记录，不会自动成为长期经验。")
            session = gr.State(value=None)
            chatbot = gr.Chatbot(type="messages", height=520)
            gr.ChatInterface(
                fn=respond, chatbot=chatbot,
                additional_inputs=[session], additional_outputs=[session],
                textbox=gr.Textbox(placeholder="输入消息…", container=False))
        with gr.Tab("经验库"):
            gr.Markdown(
                "经验默认处于待审核状态。可查看、停用或重新启用；停用不会删除原始记录。"
                "只有审核通过且针对精确任务完成适用性评估的记录，才可能进入显式开启的经验辅助路线。")
            memory_json = gr.JSON(label="经验记录（含审核与适用性历史）", value=refresh_memories())
            refresh_button = gr.Button("刷新经验列表")
            refresh_button.click(fn=refresh_memories, outputs=memory_json)
            with gr.Accordion("新增经验", open=False):
                context = gr.Textbox(label="发生情境")
                claim = gr.Textbox(label="候选结论")
                evidence = gr.Textbox(label="证据")
                outcome = gr.Textbox(label="观察结果")
                scope = gr.Textbox(label="适用范围")
                failure = gr.Textbox(label="失效条件")
                confidence = gr.Slider(0, 1, value=0.5, step=0.05, label="主观置信度（非校准概率）")
                source = gr.Textbox(label="来源")
                kind = gr.Dropdown(
                    choices=["unclassified", "success", "failure", "counterexample", "neutral"],
                    value="unclassified", label="经验类型")
                save_button = gr.Button("保存为待审核经验", variant="primary")
                save_status = gr.Textbox(label="保存结果", interactive=False)
                save_button.click(
                    fn=save_memory,
                    inputs=[context, claim, evidence, outcome, scope, failure, confidence, source, kind],
                    outputs=[save_status, memory_json])
            with gr.Accordion("停用 / 重新启用经验", open=False):
                status_id = gr.Textbox(label="经验 ID")
                with gr.Row():
                    disable_button = gr.Button("停用")
                    enable_button = gr.Button("重新启用")
                status_message = gr.Textbox(label="状态", interactive=False)
                disable_button.click(
                    fn=lambda experience_id: set_memory_status(experience_id, False),
                    inputs=status_id, outputs=[status_message, memory_json])
                enable_button.click(
                    fn=lambda experience_id: set_memory_status(experience_id, True),
                    inputs=status_id, outputs=[status_message, memory_json])
            with gr.Accordion("质量审核", open=False):
                review_id = gr.Textbox(label="经验 ID")
                reviewer = gr.Textbox(label="审核者标识")
                decision = gr.Dropdown(
                    choices=["accepted", "limited", "rejected", "needs-more-evidence"],
                    value="limited", label="审核决定")
                review_rationale = gr.Textbox(label="审核理由")
                review_button = gr.Button("记录审核")
                review_status = gr.Textbox(label="审核结果", interactive=False)
                review_button.click(
                    fn=review_memory, inputs=[review_id, reviewer, decision, review_rationale],
                    outputs=[review_status, memory_json])
            with gr.Accordion("任务适用性评估", open=False):
                assess_id = gr.Textbox(label="经验 ID")
                assessor = gr.Textbox(label="评估者标识")
                task_context = gr.Textbox(label="精确任务文本（必须与之后提问完全一致）")
                scope_check = gr.Dropdown(
                    choices=["satisfied", "violated", "unknown"],
                    value="unknown", label="适用范围检查")
                failure_check = gr.Dropdown(
                    choices=["not-triggered", "triggered", "unknown"],
                    value="unknown", label="失效条件检查")
                assess_rationale = gr.Textbox(label="评估理由")
                assess_button = gr.Button("记录适用性评估")
                assess_status = gr.Textbox(label="评估结果", interactive=False)
                assess_button.click(
                    fn=assess_memory,
                    inputs=[assess_id, assessor, task_context, scope_check, failure_check, assess_rationale],
                    outputs=[assess_status, memory_json])

        gr.Markdown("会话记录与经验记录保存在指定 store 中；模型回答不会自动写入长期经验。")

    auth = None
    if args.share:
        password = args.auth_password or secrets.token_urlsafe(18)
        auth = (args.auth_username, password)
        print(f"Gradio login username: {args.auth_username}")
        print(f"Gradio login password: {password}")
    elif args.auth_password:
        auth = (args.auth_username, args.auth_password)
    demo.queue().launch(
        server_name=args.server_name, server_port=args.server_port,
        share=args.share, auth=auth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
