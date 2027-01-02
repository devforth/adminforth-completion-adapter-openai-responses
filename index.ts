import { DEFAULT_MODEL, type AdapterOptions } from "./types.js";
import type {
  CompletionAdapter,
  CompletionTool,
} from "adminforth";
import { encoding_for_model, get_encoding, type TiktokenModel } from "tiktoken";
import {
  OpenAIResponsesService,
  type CompletionRequestInput,
  type CompletionResult,
  type ReasoningEffort,
  type StreamChunkCallback,
} from "./openai.js";
import {
  createLangChainAgentSpec,
  type AgentModelPurpose,
} from "./langchain.js";

export type { AdapterOptions } from "./types.js";

class CompletionAdapterOpenAIResponses
  implements CompletionAdapter
{
  options: AdapterOptions;
  private encoding: ReturnType<typeof encoding_for_model>;
  private activeAbortControllers = new Set<AbortController>();
  private openAi: OpenAIResponsesService;

  constructor(options: AdapterOptions) {
    this.options = options;
    this.openAi = new OpenAIResponsesService(options);

    try {
      this.encoding = encoding_for_model(
        (this.options.model || DEFAULT_MODEL) as TiktokenModel,
      );
    } catch {
      // tiktoken does not know GPT-6 models; o200k_base is its newest OpenAI encoding.
      this.encoding = get_encoding("o200k_base");
    }
  }

  validate() {
    if (!this.options.openAiApiKey) {
      throw new Error("openAiApiKey is required");
    }
  }

  measureTokensCount(content: string): number {
    return this.encoding.encode(content).length;
  }

  abort() {
    this.activeAbortControllers.forEach((controller) => controller.abort());
  }

  isGenerationInProgress() {
    return this.activeAbortControllers.size > 0;
  }

  private getConfiguredBaseUrl() {
    return this.options.baseUrl;
  }

  private shouldUseCompletionApi() {
    if (typeof this.options.useCompletionApi === "boolean") {
      return this.options.useCompletionApi;
    }

    return false;
  }

  getLangChainAgentSpec(params: {
    maxTokens: number;
    purpose: AgentModelPurpose;
  }) {
    return createLangChainAgentSpec({
      options: this.options,
      maxTokens: params.maxTokens,
      purpose: params.purpose,
      configuredBaseUrl: this.getConfiguredBaseUrl(),
      clientConfiguration: this.openAi.getClientConfiguration(),
      useCompletionApi: this.shouldUseCompletionApi(),
    });
  }

  complete = async (
    requestOrContent: CompletionRequestInput | string,
    maxTokens = 50,
    outputSchema?: any,
    reasoningEffort: ReasoningEffort = "low",
    toolsOrOnChunk?: CompletionTool[] | StreamChunkCallback,
    onChunk?: StreamChunkCallback,
  ): Promise<CompletionResult> => {
    const request =
      typeof requestOrContent === "string"
        ? {
            content: requestOrContent,
            maxTokens,
            outputSchema,
            reasoningEffort,
            tools: Array.isArray(toolsOrOnChunk) ? toolsOrOnChunk : undefined,
            onChunk:
              typeof toolsOrOnChunk === "function"
                ? toolsOrOnChunk
                : onChunk,
          }
        : requestOrContent;
    const { signal: requestSignal } = request;
    const abortController = new AbortController();
    this.activeAbortControllers.add(abortController);
    const abortFromRequestSignal = () => abortController.abort(requestSignal?.reason);

    if (requestSignal?.aborted) {
      abortController.abort(requestSignal.reason);
    } else {
      requestSignal?.addEventListener("abort", abortFromRequestSignal, { once: true });
    }

    try {
      return await this.openAi.complete(request, abortController.signal);
    } finally {
      requestSignal?.removeEventListener("abort", abortFromRequestSignal);
      this.activeAbortControllers.delete(abortController);
    }
  };
}

export { CompletionAdapterOpenAIResponses };
export default CompletionAdapterOpenAIResponses;
