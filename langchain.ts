import { AIMessage, SystemMessage, type BaseMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { convertToOpenAITool } from "@langchain/core/utils/function_calling";
import { ChatOpenAI } from "@langchain/openai";
import { createMiddleware } from "langchain";
import { DEFAULT_MODEL, type AdapterOptions } from "./types.js";

type ReasoningEffort =
  | "none"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh";

export type AgentModelPurpose = "primary" | "summary";

type OpenAiResponsesMetadata = {
  id?: string;
};

type OpenAiResponsesContext = {
  sessionId: string;
  turnId: string;
  abortSignal?: AbortSignal;
};
type ExtraReasoning = NonNullable<
  AdapterOptions["extraRequestBodyParameters"]
>["reasoning"];

function buildReasoningConfig(params: {
  reasoning?: ExtraReasoning;
  effort: Exclude<ReasoningEffort, "none"> | ReasoningEffort;
  includeSummary: boolean;
}) {
  return {
    // `reasoning.summary` is a Responses-API-only field; setting it makes
    // LangChain force the Responses API even when `useResponsesApi` is false
    // (see _useResponsesApi). Omit it on the Completions path so the request
    // actually goes to /chat/completions.
    ...(params.includeSummary ? { summary: "auto" } : {}),
    effort: params.effort,
    ...(params.reasoning ?? {}),
  };
}

function getTurnKey(context: OpenAiResponsesContext) {
  return `${context.sessionId}:${context.turnId}`;
}

function getResponseId(message: AIMessage) {
  const metadata = message.response_metadata as OpenAiResponsesMetadata | undefined;
  return metadata?.id ?? null;
}

function getPreviousResponseId(modelSettings?: Record<string, unknown>) {
  return (modelSettings as { previous_response_id?: string } | undefined)
    ?.previous_response_id;
}

function getContinuationMessages<T extends { response_metadata?: unknown }>(
  messages: T[],
  previousResponseId: string,
) {
  let continuationStartIndex: number | null = null;

  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];

    if (
      AIMessage.isInstance(message) &&
      (message.response_metadata as OpenAiResponsesMetadata | undefined)?.id ===
        previousResponseId
    ) {
      continuationStartIndex = index + 1;
      break;
    }
  }

  if (continuationStartIndex === null) {
    return null;
  }

  return messages.slice(continuationStartIndex);
}

function additionalToolsMessage(tool: StructuredToolInterface) {
  return new SystemMessage({
    content: [{
      type: "additional_tools",
      role: "developer",
      tools: [{ type: "function", ...convertToOpenAITool(tool, { strict: false }).function }],
    }],
  });
}

function hasAdditionalTools(messages: BaseMessage[]) {
  return messages.some((message) => SystemMessage.isInstance(message));
}

function createOpenAiResponsesContinuationMiddleware() {
  const responseIdsByTurn = new Map<string, string>();

  return createMiddleware({
    name: "OpenAiResponsesContinuationMiddleware",
    async wrapModelCall(request, handler) {
      const context = request.runtime.context as OpenAiResponsesContext;
      const turnKey = getTurnKey(context);
      const previousResponseId =
        getPreviousResponseId(request.modelSettings) ??
        responseIdsByTurn.get(turnKey);
      const continuationMessages = previousResponseId && !hasAdditionalTools(request.messages)
        ? getContinuationMessages(request.messages, previousResponseId)
        : null;

      const response = (await handler(
        previousResponseId && continuationMessages
          ? {
              ...request,
              messages: continuationMessages,
              systemPrompt: "",
              modelSettings: {
                ...request.modelSettings,
                previous_response_id: previousResponseId,
              },
            }
          : request,
      )) as AIMessage;

      const responseId = getResponseId(response);

      if (responseId) {
        responseIdsByTurn.set(turnKey, responseId);
      } else {
        responseIdsByTurn.delete(turnKey);
      }

      return response;
    },
  });
}

export function createLangChainAgentSpec(params: {
  options: AdapterOptions;
  maxTokens: number;
  purpose: AgentModelPurpose;
  configuredBaseUrl?: string;
  clientConfiguration?: Record<string, unknown>;
  useCompletionApi: boolean;
}) {
  const extraRequestBodyParameters =
    params.options.extraRequestBodyParameters || {};
  const { reasoning, ...modelKwargs } = extraRequestBodyParameters;
  const normalizedModelKwargs = { ...modelKwargs };
  // in modelKwargs the extra tools would replace the tools of the agent
  const extraTools = params.useCompletionApi ? undefined : modelKwargs.tools;
  if (extraTools) {
    delete normalizedModelKwargs.tools;
  }
  // with store: false OpenAI keeps no response to continue from, so every call
  // sends the whole conversation, with the reasoning encrypted
  const isStateless = !params.useCompletionApi && modelKwargs.store === false;

  const chatOpenAiOptions: Record<string, unknown> = {
    model: params.options.model || DEFAULT_MODEL,
    apiKey: params.options.openAiApiKey,
    maxTokens: params.maxTokens,
    // Emit a boolean `strict` on tool definitions instead of LangChain's default
    // `null` (which it sends when this is unset). OpenAI tolerates `null`, but
    // stricter OpenAI-compatible providers (e.g. OVH) reject it with
    // `422 ... tools[0]: invalid type: null, expected a boolean`. `false` is
    // equivalent to `null` here (non-strict) and applies to both API paths.
    supportsStrictToolCalling: false,
    reasoning: buildReasoningConfig({
      reasoning,
      effort: "low",
      includeSummary: !params.useCompletionApi,
    }),
    modelKwargs: normalizedModelKwargs,
    zdrEnabled: isStateless,
  };

  chatOpenAiOptions.useResponsesApi = !params.useCompletionApi;

  let supportsResponseContinuation = true;
  if (params.useCompletionApi || isStateless) {
    supportsResponseContinuation = false;
  }

  if (params.clientConfiguration) {
    chatOpenAiOptions.configuration = params.clientConfiguration;
  }

  const model = new ChatOpenAI(chatOpenAiOptions as any);

  if (extraTools) {
    const bindTools = model.bindTools.bind(model);
    // bindTools knows a function only in the form of the completions API
    const extra = extraTools.map((tool: any) => tool.type === 'function' && !tool.function ? { ...tool, function: { parameters: null, ...tool } } : tool);
    model.bindTools = (tools, kwargs) => bindTools([...tools, ...extra], kwargs);
  }

  return {
    model,
    middleware:
      params.purpose === "primary" && supportsResponseContinuation
        ? [createOpenAiResponsesContinuationMiddleware()]
        : [],
    ...(model.profile.midConversationTools ? { midConversationToolMessage: additionalToolsMessage } : {}),
  };
}
