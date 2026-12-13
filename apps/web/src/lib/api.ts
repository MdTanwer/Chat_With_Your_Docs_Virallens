import axios, { AxiosError, type AxiosRequestConfig } from 'axios';
import type {
  ApiErrorResponse,
  AuthMeResponse,
  AuthUser,
  ChatMessage,
  ConversationSummary,
  DocumentDetailResponse,
  DocumentSummaryItem,
  HealthCheckResponse,
  LoginInput,
  SignupInput,
} from '@repo/shared';

export class ApiClientError extends Error {
  readonly status: number;
  readonly code?: string;
  readonly details?: Record<string, string[]>;

  constructor(status: number, body: ApiErrorResponse) {
    super(body.error);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = body.code;
    this.details = body.details;
  }
}

export const apiClient = axios.create({
  withCredentials: true,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => {
    if (error instanceof AxiosError && error.response) {
      const { status, data } = error.response;
      const parsed = data as Partial<ApiErrorResponse> | undefined;
      const payload: ApiErrorResponse =
        parsed && typeof parsed.error === 'string'
          ? {
              error: parsed.error,
              code: parsed.code,
              details: parsed.details,
            }
          : { error: `Request failed with status ${status}` };

      return Promise.reject(new ApiClientError(status, payload));
    }
    return Promise.reject(error);
  }
);

async function requestJson<T>(config: AxiosRequestConfig): Promise<T> {
  const response = await apiClient.request<T>(config);
  return response.data;
}

export const api = {
  health: {
    check(): Promise<HealthCheckResponse> {
      return requestJson<HealthCheckResponse>({
        url: '/api/health',
        method: 'GET',
      });
    },
  },
  auth: {
    login(input: LoginInput): Promise<{ user: AuthUser }> {
      return requestJson<{ user: AuthUser }>({
        url: '/api/auth/login',
        method: 'POST',
        data: input,
      });
    },
    signup(input: SignupInput): Promise<{ user: AuthUser }> {
      return requestJson<{ user: AuthUser }>({
        url: '/api/auth/signup',
        method: 'POST',
        data: input,
      });
    },
    logout(): Promise<void> {
      return requestJson<void>({
        url: '/api/auth/logout',
        method: 'POST',
      });
    },
    me(): Promise<AuthMeResponse> {
      return requestJson<AuthMeResponse>({
        url: '/api/auth/me',
        method: 'GET',
      });
    },
  },
  documents: {
    list(): Promise<{ documents: DocumentSummaryItem[] }> {
      return requestJson<{ documents: DocumentSummaryItem[] }>({
        url: '/api/documents',
        method: 'GET',
      });
    },
    get(id: string): Promise<DocumentDetailResponse> {
      return requestJson<DocumentDetailResponse>({
        url: `/api/documents/${encodeURIComponent(id)}`,
        method: 'GET',
      });
    },
    fileUrl(documentId: string, versionId?: string | null): string {
      const base = `/api/documents/${encodeURIComponent(documentId)}/file`;
      return versionId
        ? `${base}?versionId=${encodeURIComponent(versionId)}`
        : base;
    },
    upload(
      file: File,
      onProgress?: (percent: number) => void
    ): Promise<{ document: DocumentSummaryItem }> {
      const formData = new FormData();
      formData.append('file', file);
      return requestJson<{ document: DocumentSummaryItem }>({
        url: '/api/documents/upload',
        method: 'POST',
        data: formData,
        headers: { 'Content-Type': undefined },
        onUploadProgress: (evt) => {
          if (onProgress && evt.total) {
            onProgress(Math.round((evt.loaded * 100) / evt.total));
          }
        },
      });
    },
    uploadVersion(
      documentId: string,
      file: File,
      onProgress?: (percent: number) => void
    ): Promise<{ document: DocumentSummaryItem }> {
      const formData = new FormData();
      formData.append('file', file);
      return requestJson<{ document: DocumentSummaryItem }>({
        url: `/api/documents/${encodeURIComponent(documentId)}/versions`,
        method: 'POST',
        data: formData,
        headers: { 'Content-Type': undefined },
        onUploadProgress: (evt) => {
          if (onProgress && evt.total) {
            onProgress(Math.round((evt.loaded * 100) / evt.total));
          }
        },
      });
    },
    retry(documentId: string): Promise<{ document: DocumentSummaryItem }> {
      return requestJson<{ document: DocumentSummaryItem }>({
        url: `/api/documents/${encodeURIComponent(documentId)}/retry`,
        method: 'POST',
      });
    },
    remove(documentId: string): Promise<void> {
      return requestJson<void>({
        url: `/api/documents/${encodeURIComponent(documentId)}`,
        method: 'DELETE',
      });
    },
  },
  conversations: {
    list(): Promise<{ conversations: ConversationSummary[] }> {
      return requestJson<{ conversations: ConversationSummary[] }>({
        url: '/api/conversations',
        method: 'GET',
      });
    },
    create(title?: string): Promise<{ conversation: ConversationSummary }> {
      return requestJson<{ conversation: ConversationSummary }>({
        url: '/api/conversations',
        method: 'POST',
        data: title ? { title } : {},
      });
    },
    messages(id: string): Promise<{ messages: ChatMessage[] }> {
      return requestJson<{ messages: ChatMessage[] }>({
        url: `/api/conversations/${encodeURIComponent(id)}/messages`,
        method: 'GET',
      });
    },
    remove(id: string): Promise<void> {
      return requestJson<void>({
        url: `/api/conversations/${encodeURIComponent(id)}`,
        method: 'DELETE',
      });
    },
  },
};
