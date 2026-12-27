import { apiGet } from "@/services/apiClient";
import type {
  EvaluationDetail,
  EvaluationListResponse,
  EvaluationQuestionsResponse,
  EvaluationSummary,
} from "@/types/evaluation";

export interface ListEvaluationsParams {
  limit?: number;
  offset?: number;
  status?: string;
  signal?: AbortSignal;
}

export interface GetEvaluationQuestionsParams {
  limit?: number;
  offset?: number;
  pipeline?: string;
  method?: string;
  is_answerable?: boolean;
  signal?: AbortSignal;
}

export function listEvaluations(
  params: ListEvaluationsParams = {},
): Promise<EvaluationListResponse> {
  return apiGet<EvaluationListResponse>("/evaluations", {
    query: {
      limit: params.limit ?? 20,
      offset: params.offset ?? 0,
      status: params.status || undefined,
    },
    signal: params.signal,
  });
}

export function getEvaluationDetail(
  runId: string,
  options?: { signal?: AbortSignal },
): Promise<EvaluationDetail> {
  return apiGet<EvaluationDetail>(
    `/evaluations/${encodeURIComponent(runId)}`,
    { signal: options?.signal },
  );
}

export function getEvaluationSummary(
  runId: string,
  options?: { signal?: AbortSignal },
): Promise<EvaluationSummary> {
  return apiGet<EvaluationSummary>(
    `/evaluations/${encodeURIComponent(runId)}/summary`,
    { signal: options?.signal },
  );
}

export function getEvaluationQuestions(
  runId: string,
  params: GetEvaluationQuestionsParams = {},
): Promise<EvaluationQuestionsResponse> {
  return apiGet<EvaluationQuestionsResponse>(
    `/evaluations/${encodeURIComponent(runId)}/questions`,
    {
      query: {
        limit: params.limit ?? 10,
        offset: params.offset ?? 0,
        pipeline: params.pipeline || undefined,
        method: params.method || undefined,
        is_answerable:
          params.is_answerable === undefined ? undefined : params.is_answerable,
      },
      signal: params.signal,
    },
  );
}
