import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, assert_never

from aidial_sdk.chat_completion import CacheBreakpoint, FinishReason, Tool
from aidial_sdk.chat_completion import ToolChoice as DialToolChoice
from aidial_sdk.chat_completion.request import (
    ResponseFormat,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
)
from anthropic.types.beta import (
    BetaCacheControlEphemeralParam as CacheControlEphemeralParam,
)
from anthropic.types.beta import BetaContentBlockParam as ContentBlockParam
from anthropic.types.beta import (
    BetaJSONOutputFormatParam as JSONOutputFormatParam,
)
from anthropic.types.beta import BetaMessageParam as MessageParam
from anthropic.types.beta import BetaOutputConfigParam as OutputConfigParam
from anthropic.types.beta import BetaStopReason as ClaudeStopReason
from anthropic.types.beta import BetaTextBlockParam as TextBlockParam
from anthropic.types.beta import BetaToolChoiceAnyParam as ToolChoiceAnyParam
from anthropic.types.beta import BetaToolChoiceAutoParam as ToolChoiceAutoParam
from anthropic.types.beta import BetaToolChoiceNoneParam as ToolChoiceNoneParam
from anthropic.types.beta import BetaToolChoiceParam as ToolChoice
from anthropic.types.beta import BetaToolChoiceToolParam as ToolChoiceToolParam
from anthropic.types.beta import BetaToolParam as ToolParam
from anthropic.types.beta import BetaUsage as Usage

from aidial_adapter_anthropic._utils.json import traverse_json
from aidial_adapter_anthropic._utils.list import ListProjection, group_by
from aidial_adapter_anthropic.adapter._claude.blocks import (
    create_text_block,
    create_tool_result_block,
    create_tool_use_block,
)
from aidial_adapter_anthropic.adapter._claude.config import (
    ClaudeConfiguration,
    ClaudeConfigurationWithThinking,
    ClaudeEffort,
    Configuration,
)
from aidial_adapter_anthropic.adapter._claude.params import WebSearchToolParam
from aidial_adapter_anthropic.adapter._claude.state import (
    get_message_content_from_state,
)
from aidial_adapter_anthropic.adapter._errors import ValidationError
from aidial_adapter_anthropic.dial._attachments import (
    AttachmentProcessors,
    WithResources,
)
from aidial_adapter_anthropic.dial._message import (
    AIRegularMessage,
    AIToolCallMessage,
    BaseMessage,
    HumanRegularMessage,
    HumanToolResultMessage,
    SystemMessage,
)
from aidial_adapter_anthropic.dial.request import AdapterRequest
from aidial_adapter_anthropic.dial.static_tools import parse_static_function
from aidial_adapter_anthropic.dial.token_usage import TokenUsage
from aidial_adapter_anthropic.dial.tools import ToolsConfig, ToolsMode

_log = logging.getLogger(__name__)

_DialMessage = BaseMessage | HumanToolResultMessage | AIToolCallMessage
_ClaudeMessagesElem = tuple[WithResources[MessageParam], set[int]]
ClaudeMessagesList = list[_ClaudeMessagesElem]
ClaudeMessages = ListProjection[WithResources[MessageParam]]


def to_claude_cache_control(
    cache_breakpoint: CacheBreakpoint,
) -> CacheControlEphemeralParam:
    extra = cache_breakpoint.model_extra or {}
    # A client-supplied "type" is passed through for Claude to validate.
    return CacheControlEphemeralParam(**{"type": "ephemeral", **extra})


def _add_cache_control(
    message: _DialMessage, claude_messages: Sequence[ContentBlockParam]
) -> None:
    if (breakpoint := message.cache_breakpoint) is None:
        return

    for block in reversed(claude_messages):
        if (
            isinstance(block, dict)
            and block["type"] != "thinking"
            and block["type"] != "redacted_thinking"
        ):
            block["cache_control"] = to_claude_cache_control(breakpoint)
            return


def _get_claude_message_role(
    dial_message: _DialMessage,
) -> Literal["assistant", "user", "system"]:
    match dial_message:
        case AIRegularMessage() | AIToolCallMessage():
            return "assistant"
        case HumanRegularMessage() | HumanToolResultMessage():
            return "user"
        case SystemMessage():
            return "system"
        case _:
            assert_never(dial_message)


def _merge_messages_with_same_role(messages: ClaudeMessages) -> ClaudeMessages:
    def _key(message: _ClaudeMessagesElem) -> str:
        return message[0].payload["role"]

    def _merge_message_param(
        msg1: MessageParam, msg2: MessageParam
    ) -> MessageParam:
        content1 = msg1["content"]
        content2 = msg2["content"]

        if isinstance(content1, str):
            content1 = [TextBlockParam(type="text", text=content1)]

        if isinstance(content2, str):
            content2 = [TextBlockParam(type="text", text=content2)]

        return MessageParam(
            role=msg1["role"],
            content=list(content1) + list(content2),
        )

    def _merge(
        a: _ClaudeMessagesElem, b: _ClaudeMessagesElem
    ) -> _ClaudeMessagesElem:
        (msg1, set1), (msg2, set2) = a, b
        payload = _merge_message_param(msg1.payload, msg2.payload)
        resources = msg1.resources + msg2.resources
        return (WithResources(payload, resources), set1 | set2)

    return ListProjection(group_by(messages.lst, _key, lambda x: x, _merge))


async def _get_claude_blocks(
    handlers: AttachmentProcessors[
        TextBlockParam, ContentBlockParam, Configuration
    ],
    message: (
        SystemMessage
        | HumanRegularMessage
        | AIRegularMessage
        | AIToolCallMessage
        | HumanToolResultMessage
    ),
    message_idx: int,
) -> WithResources[Sequence[ContentBlockParam]]:
    match message:
        case SystemMessage():
            content = await handlers.process_system_message(message)
            return WithResources(payload=content)

        case HumanRegularMessage():
            return await handlers.process_attachments(message)

        case HumanToolResultMessage():
            inner = await handlers.process_attachments(message)
            return WithResources(
                payload=[create_tool_result_block(message.id, inner.payload)],
                resources=inner.resources,
            )

        case AIRegularMessage():
            # Take the message content from the state if possible,
            # since it may include certain content blocks that
            # are missing from the DIAL message itself,
            # such as thinking signatures and redacted thinking blocks.
            # The attachments of such a message (e.g. web search results)
            # are not downloaded: they are superseded by the state,
            # and a page that is no longer available must not fail the request.
            if state := get_message_content_from_state(message_idx, message):
                return WithResources(payload=state)

            return await handlers.process_attachments(message)

        case AIToolCallMessage():
            blocks = [create_tool_use_block(call) for call in message.calls]
            if text_content := message.content:
                blocks.insert(0, create_text_block(text_content))

            content = WithResources(payload=blocks)
            if state := get_message_content_from_state(message_idx, message):
                content.payload = state

            return content

        case _:
            assert_never(message)


def _is_blank_content(blocks: Sequence[ContentBlockParam]) -> bool:
    return all(
        isinstance(block, dict)
        and block["type"] == "text"
        and block["text"].strip() == ""
        for block in blocks
    )


async def to_claude_messages(
    handlers: AttachmentProcessors[
        TextBlockParam, ContentBlockParam, Configuration
    ],
    messages: ListProjection[_DialMessage],
) -> tuple[list[TextBlockParam], ClaudeMessages]:
    leading_sys_messages: list[TextBlockParam] = []
    claude_messages: ClaudeMessages = ListProjection()
    dropped_indices: set[int] = set()

    for idx, (message, indices) in enumerate(messages.lst):
        if isinstance(message, SystemMessage) and not claude_messages:
            content = await handlers.process_system_message(message)
            _add_cache_control(message, content)
            leading_sys_messages.extend(content)
        else:
            blocks = await _get_claude_blocks(handlers, message, idx)

            # Claude rejects assistant messages with blank text only,
            # e.g. a failed response kept in the DIAL Chat history.
            # A dropped message is attributed to the message that follows it.
            if isinstance(message, AIRegularMessage) and _is_blank_content(
                blocks.payload
            ):
                dropped_indices |= indices
                continue

            _add_cache_control(message, blocks.payload)
            role = _get_claude_message_role(message)
            payload = MessageParam(role=role, content=blocks.payload)
            claude_messages.append(
                WithResources(payload=payload, resources=blocks.resources),
                indices | dropped_indices,
            )
            dropped_indices = set()

    if dropped_indices:
        if not claude_messages:
            raise ValidationError("Messages must contain non-whitespace text")
        # Trailing dropped messages are attributed to the last message.
        claude_messages.lst[-1][1].update(dropped_indices)

    return leading_sys_messages, _merge_messages_with_same_role(claude_messages)


def _message_to_text_blocks(payload: MessageParam) -> Iterator[TextBlockParam]:
    content = payload["content"]
    match content:
        case str():
            yield TextBlockParam(type="text", text=content)
        case Iterable():
            for elem in content:
                if isinstance(elem, dict) and elem["type"] == "text":
                    yield elem
                else:
                    _log.warning(
                        f"Unexpected non-textual message content part: {elem}"
                    )
        case _:
            assert_never(content)


def split_leading_system_messages(
    messages: ClaudeMessages,
) -> tuple[list[TextBlockParam], ClaudeMessages]:
    lst = messages.lst

    idx = 0
    while idx < len(lst) and lst[idx][0].payload["role"] == "system":
        idx += 1

    sys_messages = [
        block
        for message in lst[:idx]
        for block in _message_to_text_blocks(message[0].payload)
    ]
    return sys_messages, messages.drop(idx)


def to_dial_finish_reason(
    finish_reason: ClaudeStopReason | None,
    tools_mode: ToolsMode | None,
) -> FinishReason:
    if finish_reason is None:
        return FinishReason.STOP

    match finish_reason:
        case "end_turn":
            return FinishReason.STOP
        case "max_tokens" | "model_context_window_exceeded":
            return FinishReason.LENGTH
        case "stop_sequence" | "pause_turn" | "refusal" | "compaction":
            return FinishReason.STOP
        case "tool_use":
            match tools_mode:
                case ToolsMode.TOOLS:
                    return FinishReason.TOOL_CALLS
                case ToolsMode.FUNCTIONS:
                    return FinishReason.FUNCTION_CALL
                case None:
                    raise ValidationError(
                        "A model has called a tool, but no tools were given to the model in the first place."
                    )
                case _:
                    assert_never(tools_mode)

        case _:
            assert_never(finish_reason)


def to_dial_usage(usage: Usage) -> TokenUsage:
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    details = usage.output_tokens_details
    return TokenUsage(
        completion_tokens=usage.output_tokens,
        # Anthropic's input_tokens excludes cache tokens; OpenAI's prompt_tokens
        # is inclusive, so add them back to keep cached/write tokens a subset.
        prompt_tokens=usage.input_tokens + cache_write + cache_read,
        cache_write_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
        reasoning_tokens=details.thinking_tokens if details else 0,
    )


def _to_claude_tool(tool: Tool) -> ToolParam:
    function = tool.function
    tool_param = ToolParam(
        input_schema=function.parameters
        or {"type": "object", "properties": {}},
        name=function.name,
        description=function.description or "",
    )

    if tool.custom_fields and (
        breakpoint := tool.custom_fields.cache_breakpoint
    ):
        tool_param["cache_control"] = to_claude_cache_control(breakpoint)

    return tool_param


def _to_claude_tool_choice(
    tool_choice: Literal["auto", "none", "required"] | DialToolChoice,
    parallel_tool_calls: bool | None,
) -> ToolChoice:
    # NOTE tool_choice.disable_parallel_tool_use=True is only set when
    # the request explicitly disables parallel tool calls.
    # Independently, the adapter limits the number of generated function calls
    # to one in the functions mode.

    match tool_choice:
        case DialToolChoice(function=function):
            ret = ToolChoiceToolParam(type="tool", name=function.name)
        case "required":
            ret = ToolChoiceAnyParam(type="any")
        case "auto":
            ret = ToolChoiceAutoParam(type="auto")
        case "none":
            return ToolChoiceNoneParam(type="none")
        case _:
            assert_never(tool_choice)

    if parallel_tool_calls is False:
        ret["disable_parallel_tool_use"] = True

    return ret


@dataclass
class ClaudeToolsConfig:
    tools: list[ToolParam | WebSearchToolParam]
    tool_choice: ToolChoice | None


def to_claude_tool_config(
    tools_config: ToolsConfig | None,
) -> ClaudeToolsConfig | None:
    if tools_config is None:
        return None

    function_tools = [_to_claude_tool(tool) for tool in tools_config.tools]
    static_tools = [
        parse_static_function(str(idx), tool.static_function)
        for idx, tool in enumerate(tools_config.static_tools)
    ]
    tools: list[ToolParam | WebSearchToolParam] = function_tools + static_tools
    if not tools:
        return None

    tool_choice = (
        _to_claude_tool_choice(
            tools_config.tool_choice, tools_config.parallel_tool_calls
        )
        if function_tools
        else None
    )
    return ClaudeToolsConfig(tools=tools, tool_choice=tool_choice)


def _set_additional_properties_false(obj: dict) -> None:
    def on_dict(obj: dict) -> None:
        if obj.get("type") != "object":
            return

        if (props := obj.get("additionalProperties")) not in (None, False):
            _log.warning(
                "Only 'additionalProperties: false' is supported in the response format JSON schema; "
                f"got {props!r}. The value will be ignored and treated as false."
            )

        obj["additionalProperties"] = False

    traverse_json(obj, on_dict)


def to_claude_output_config(
    response_format: ResponseFormat | None,
    effort: ClaudeEffort | str | None,
) -> OutputConfigParam | None:
    match response_format:
        case ResponseFormatText() | None:
            output_config = None

        case ResponseFormatJsonObject():
            _log.warning(
                "JSON object response format is not supported and will be ignored."
            )
            output_config = None

        case ResponseFormatJsonSchema():
            schema = response_format.json_schema.schema_
            _set_additional_properties_false(schema)
            output_config = OutputConfigParam(
                format=JSONOutputFormatParam(type="json_schema", schema=schema)
            )

        case _:
            assert_never(response_format)

    if effort:
        output_config = output_config or OutputConfigParam()
        output_config["effort"] = effort  # type: ignore

    return output_config


def to_claude_effort(
    request: AdapterRequest, configuration: ClaudeConfiguration
) -> ClaudeEffort | str | None:
    reasoning_effort = (
        request.reasoning_effort.value if request.reasoning_effort else None
    )
    effort_from_config = (
        configuration.effort
        if isinstance(configuration, ClaudeConfigurationWithThinking)
        else None
    )

    if reasoning_effort is None:
        return effort_from_config
    if effort_from_config is None:
        return reasoning_effort
    if reasoning_effort != effort_from_config:
        raise ValidationError(
            f"Conflicting reasoning effort values: "
            f'"reasoning_effort"={reasoning_effort} and '
            f'"custom_fields.configuration.effort"={effort_from_config}. '
            f"Only one may be specified."
        )

    return reasoning_effort
