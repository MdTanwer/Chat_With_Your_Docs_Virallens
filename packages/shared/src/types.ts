// Shared TypeScript interfaces currently used by the Auth flow

export interface ApiErrorResponse {
  error: string;
  code?: string;
  details?: Record<string, string[]>;
}

export interface HealthCheckResponse {
  status: 'ok' | 'error';
  database: 'connected' | 'disconnected';
  pgvector: string | null;
}

export interface AuthUser {
  id: string;
  email: string;
  createdAt: string;
}

export interface UserQuotas {
  docsUsed: number;
  docsLimit: number;
  messagesToday: number;
  messagesDailyLimit: number;
}

export interface AuthMeResponse {
  user: AuthUser;
  quotas: UserQuotas;
}

export type DocumentStatus =
  | 'uploading'
  | 'processing'
  | 'ready'
  | 'superseded'
  | 'failed';

export interface DocumentSummaryItem {
  id: string;
  title: string;
  activeVersionId: string | null;
  versionNumber: number;
  originalFilename: string;
  fileSizeBytes: number;
  pageCount: number | null;
  status: DocumentStatus;
  processingProgress?: number;
  processingStage?: string | null;
  errorMessage: string | null;
  summary: string | null;
  topics: string[];
  suggestedQuestions: string[];
  createdAt: string;
  updatedAt: string;
}

export interface DocumentVersionItem {
  id: string;
  versionNumber: number;
  originalFilename: string;
  fileSizeBytes: number;
  pageCount: number | null;
  status: DocumentStatus;
  processingProgress?: number;
  processingStage?: string | null;
  isActive: boolean;
  errorMessage: string | null;
  createdAt: string;
}

export interface DocumentDetailResponse {
  document: DocumentSummaryItem;
  versions: DocumentVersionItem[];
}

export interface CitationItem {
  index: number;
  documentId: string | null;
  documentTitle: string;
  versionId: string | null;
  pageNumber: number | null;
  sectionPath: string | null;
  excerpt: string;
  injectionFlagged: boolean;
  sourceDeleted: boolean;
}

export interface ChatMessage {
  id: string;
  conversationId: string;
  role: 'user' | 'assistant';
  content: string;
  abstained: boolean;
  sourceDeleted: boolean;
  unverified: boolean;
  contradictsSource?: boolean;
  verificationReason?: string | null;
  isAutoSummary?: boolean;
  decisionTrace?: DecisionTrace | null;
  citations: CitationItem[];
  createdAt: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
}

export interface AuthSessionResult {
  user: AuthUser;
  rawToken: string;
  expiresAt: Date;
}

export interface SanitizationResult {
  sanitizedText: string;
  injectionFlagged: boolean;
  matchedPatterns: string[];
}

export type ChunkBlockType = 'text' | 'table' | 'list' | 'heading';

export interface ParsedPage {
  pageNumber: number;
  markdown: string;
}

export interface DocumentChunk {
  chunkIndex: number;
  pageNumber: number;
  sectionPath: string | null;
  blockType: ChunkBlockType;
  rawContent: string;
  contextualContent: string;
  tokenCount: number;
  contentHash: string;
}

export type TokenCounter = (text: string) => number | Promise<number>;

export interface RawSegment {
  blockType: ChunkBlockType;
  sectionPath: string | null;
  content: string;
  isCodeBlock?: boolean;
}

export interface ChunkDocumentOptions {
  proseTargetTokens?: number;
  proseOverlapTokens?: number;
  tableMaxTokens?: number;
  countTokens?: TokenCounter;
}

export interface NliScores {
  entailment: number;
  contradiction: number;
  neutral: number;
}

export interface RerankableChunk {
  content: string;
  cosineSimilarity?: number;
}

export type RerankedChunk<T extends RerankableChunk> = T & {
  rerankScore: number;
};

export interface RerankOptions {
  maxCandidates?: number;
}

export interface LlmCallOptions {
  maxTokens?: number;
  temperature?: number;
  timeoutMs?: number;
  maxRetries?: number;
  jsonMode?: boolean;
  signal?: AbortSignal;
}

export interface PdfValidationResult {
  pageCount: number;
}

export interface ParsedPdfResult {
  pageCount: number;
  pages: ParsedPage[];
}

export interface IngestJobPayload {
  userId: string;
  documentId: string;
  versionId: string;
  storageKey: string;
  pageCount: number;
  title: string;
  originalFilename: string;
}

export interface PurgeJobPayload {
  userId: string;
  documentId: string;
}

// --- User & Quota Repository Types ---

export interface UserRow {
  id: string;
  email: string;
  created_at: Date;
}

export interface UserWithPasswordRow extends UserRow {
  password_hash: string;
}

export interface UserQuotaCounts {
  docsUsed: number;
  messagesToday: number;
}

// --- Document Repository Types ---

export interface DocumentSummaryRow {
  id: string;
  title: string;
  active_version_id: string | null;
  version_number: number;
  original_filename: string;
  file_size_bytes: string | number;
  page_count: number | null;
  status: DocumentStatus;
  processing_progress: number;
  processing_stage: string | null;
  error_message: string | null;
  summary: string | null;
  topics: string[] | null;
  suggested_questions: string[] | null;
  created_at: Date;
  updated_at: Date;
}

export interface DocumentVersionRow {
  id: string;
  version_number: number;
  original_filename: string;
  file_size_bytes: string | number;
  page_count: number | null;
  status: DocumentStatus;
  processing_progress: number;
  processing_stage: string | null;
  is_active: boolean;
  error_message: string | null;
  created_at: Date;
}

export interface CreateDocumentWithVersionParams {
  userId: string;
  documentId?: string;
  versionId?: string;
  title: string;
  originalFilename: string;
  mimeType: string;
  fileSizeBytes: number;
  contentHash: string;
  storageKey: string;
  embeddingModel: string;
  pageCount: number;
}

export interface CreateNewDocumentVersionParams {
  userId: string;
  documentId: string;
  versionId?: string;
  originalFilename: string;
  mimeType: string;
  fileSizeBytes: number;
  contentHash: string;
  storageKey: string;
  embeddingModel: string;
  pageCount: number;
}

export interface CreatedDocumentVersionResult {
  document: DocumentSummaryItem;
  versionId: string;
}

export interface RetryableDocumentVersion {
  versionId: string;
  storageKey: string;
  pageCount: number;
  originalFilename: string;
  title: string;
}

export interface DocumentVersionFileRecord {
  documentId: string;
  versionId: string;
  versionNumber: number;
  originalFilename: string;
  mimeType: string;
  fileSizeBytes: number;
  pageCount: number | null;
  storageKey: string;
  isActive: boolean;
}

export interface ActivateVersionWithChunksParams {
  userId: string;
  documentId: string;
  versionId: string;
  chunks: DocumentChunk[];
  embeddings: number[][];
  injectionFlaggedByChunk: boolean[];
  summary: string | null;
  topics: string[];
  suggestedQuestions: string[];
}

export interface ActivateVersionResult {
  activated: boolean;
  reason?: string;
}

export interface StaleSoftDeletedDocument {
  documentId: string;
  userId: string;
}

// --- Conversation & Message Repository Types ---

export interface ConversationRow {
  id: string;
  title: string;
  created_at: Date;
  updated_at: Date;
}

export interface MessageRow {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant';
  content: string;
  abstained: boolean;
  source_deleted: boolean;
  unverified: boolean;
  contradicts_source: boolean;
  verification_reason: string | null;
  is_auto_summary: boolean;
  decision_trace?: DecisionTrace | null;
  citations: CitationItem[] | unknown;
  created_at: Date;
}

export interface CreateMessageParams {
  conversationId: string;
  userId: string;
  role: 'user' | 'assistant';
  content: string;
  abstained?: boolean;
  sourceDeleted?: boolean;
  unverified?: boolean;
  contradictsSource?: boolean;
  verificationReason?: string | null;
  isAutoSummary?: boolean;
  decisionTrace?: DecisionTrace | null;
  citedDocumentIds?: string[];
  citations?: CitationItem[];
}

// --- ONNX Worker & Pool Types ---

export type OnnxTaskPayload =
  | { task: 'embed'; texts: string[] }
  | { task: 'rerank'; query: string; passages: string[] }
  | { task: 'nli'; pairs: Array<{ premise: string; hypothesis: string }> };

export interface OnnxQueuedTask {
  id: number;
  payload: OnnxTaskPayload;
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

export interface OnnxWorkerConfig {
  embeddingModel: string;
  rerankerModel: string;
  nliModel: string;
  intraOpThreads: number;
  cacheDir?: string;
}

export type OnnxWorkerRequest =
  | { id: number; task: 'embed'; texts: string[] }
  | { id: number; task: 'rerank'; query: string; passages: string[] }
  | {
    id: number;
    task: 'nli';
    pairs: Array<{ premise: string; hypothesis: string }>;
  };

// --- Chat Streaming & Frontend Feature Component Types ---

export interface ChatStreamEventPayload {
  type?: string;
  status?: 'completed' | 'failed' | 'cancelled';
  delta?: string;
  content?: string;
  citations?: CitationItem[];
  abstained?: boolean;
  sourceDeleted?: boolean;
  unverified?: boolean;
  contradictsSource?: boolean;
  verificationReason?: string;
  isAutoSummary?: boolean;
  decisionTrace?: DecisionTrace | null;
  message?: string;
  error?: string;
}

export interface SendMessageOptions {
  conversationId: string;
  question: string;
  documentIds?: string[];
  onDone?: (payload?: ChatStreamEventPayload) => void;
  onUnauthorized?: () => void;
}

export interface AuthFormProps {
  mode: 'login' | 'signup';
}

export type AuthFieldErrors = Partial<Record<'email' | 'password', string>>;

export interface ChatPaneProps {
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  messages: ChatMessage[];
  readyDocuments: DocumentSummaryItem[];
  selectedDocIds: string[];
  streaming: boolean;
  streamError: string | null;
  loadingMessages?: boolean;
  creatingConversation?: boolean;
  deletingConversation?: boolean;
  messagesToday: number;
  messagesDailyLimit: number;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => Promise<void>;
  onDeleteConversation: (id: string) => Promise<void>;
  onSendQuestion: (question: string) => Promise<void>;
  onStopStreaming: () => void;
  onInspectCitation: (citation: CitationItem) => void;
  onClearStreamError?: () => void;
}

export interface DocumentListProps {
  documents: DocumentSummaryItem[];
  selectedDocIds: string[];
  docsUsed: number;
  docsLimit: number;
  loading: boolean;
  onToggleSelect: (docId: string) => void;
  onSetSelectedDocIds?: (ids: string[]) => void;
  onOpenUpload: () => void;
  onUploadVersion: (doc: DocumentSummaryItem) => void;
  onRetry: (docId: string) => Promise<void>;
  onDelete: (docId: string) => Promise<void>;
  onSelectStarterQuestion: (question: string, docId: string) => void;
}

export interface CachedDocumentVersions {
  latestVersionNumber: number;
  versions: DocumentVersionItem[];
}

export interface SafeMarkdownProps {
  content: string;
  onSelectCitation?: (citationIndex: number) => void;
}

export interface SourceInspectorProps {
  citation: CitationItem | null;
  onClose: () => void;
}

export interface PdfPageViewerProps {
  documentId: string;
  versionId?: string | null;
  initialPage?: number | null;
  highlightText?: string | null;
  documentTitle: string;
}

export interface DecisionTracePanelProps {
  trace: DecisionTrace;
  citations: CitationItem[];
  defaultExpanded?: boolean;
  onInspectCitation: (citation: CitationItem) => void;
}

export interface UploadModalProps {
  open: boolean;
  existingDocuments: DocumentSummaryItem[];
  targetDocument?: DocumentSummaryItem | null;
  onClose: () => void;
  onUploaded: (document: DocumentSummaryItem) => void;
}

export interface WorkspaceHeaderProps {
  userEmail: string;
  loggingOut: boolean;
  error: string | null;
  onLogout: () => Promise<void>;
  onDismissError: () => void;
}

export interface UseDocumentsOptions {
  enabled: boolean;
  onError: (message: string) => void;
  onClearError: () => void;
  onAfterDelete?: () => Promise<void>;
}

export interface UseConversationsOptions {
  enabled: boolean;
  onError: (message: string) => void;
  onClearError: () => void;
  onClearCitation: () => void;
  onStreamDone?: (payload?: ChatStreamEventPayload) => void;
  onUnauthorized?: () => void;
}

// --- Hybrid Retrieval & Summary Routing Types ---

export interface ReadyDocumentScopeRow {
  id: string;
  title: string;
  active_version_id: string;
  summary: string | null;
  topics: string[] | null;
}

export interface RetrievalChunkRow {
  id: string;
  document_id: string;
  document_title: string;
  version_id: string;
  chunk_index: number;
  page_number: number | null;
  section_path: string | null;
  block_type: ChunkBlockType;
  raw_content: string;
  contextual_content: string;
  token_count: number;
  injection_flagged: boolean;
}

export interface VectorCandidateRow extends RetrievalChunkRow {
  cosine_similarity: number | string;
}

export interface FtsCandidateRow extends RetrievalChunkRow {
  fts_rank: number | string;
}

export interface RetrievedChunkCandidate {
  id: string;
  documentId: string;
  documentTitle: string;
  versionId: string;
  chunkIndex: number;
  pageNumber: number | null;
  sectionPath: string | null;
  blockType: ChunkBlockType;
  rawContent: string;
  contextualContent: string;
  tokenCount: number;
  injectionFlagged: boolean;
  cosineSimilarity?: number;
  ftsRank?: number;
  rrfScore?: number;
}

export type RankedContextChunk = RetrievedChunkCandidate & {
  rerankScore: number;
};

export interface SummaryDocumentInfo {
  id: string;
  title: string;
  activeVersionId: string;
  summary: string | null;
  topics: string[];
}

export type RetrievalOutcome =
  | { kind: 'no_ready_documents' }
  | { kind: 'single_doc_summary'; document: SummaryDocumentInfo }
  | {
      kind: 'multi_doc_summary_clarify';
      documents: Array<{ id: string; title: string }>;
    }
  | {
      kind: 'abstain';
      reason: string;
      maxRerankScore: number;
      maxCosineSimilarity: number;
      scopeDocCount?: number;
    }
  | {
      kind: 'context';
      chunks: RankedContextChunk[];
      rerankerUsed: boolean;
      maxRerankScore: number;
      maxCosineSimilarity: number;
      scopeDocCount?: number;
    };

export interface RetrieveContextOptions {
  userId: string;
  query: string;
  documentIds?: string[];
  useReranker?: boolean;
  maxContextChunks?: number;
}

export interface VectorSearchParams {
  userId: string;
  embedding: number[];
  limit: number;
  documentIds?: string[];
}

export interface FtsSearchParams {
  userId: string;
  tsQuery: string;
  limit: number;
  documentIds?: string[];
}

// --- RAG, Citation Verification & Chat Streaming Types ---

export interface ConversationTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface NumericFact {
  value: number;
  currency?: string;
  unit?: string;
  percentage?: boolean;
  sign: 1 | -1;
  rawDate?: string;
}

export type VerificationStatus =
  | 'verified'
  | 'unverified'
  | 'contradicts_source'
  | 'nli_unavailable'
  | 'skipped';

export interface CitationVerification {
  index: number;
  entailment: number;
  contradiction: number;
  supported: boolean;
}

export interface UnitVerificationResult {
  text: string;
  citedIndices: number[];
  unverified: boolean;
  contradictsSource: boolean;
  reason: string | null;
  verificationStatus?: VerificationStatus;
  citationVerifications?: CitationVerification[];
}

export type DecisionOutcome =
  | 'answered'
  | 'abstained'
  | 'auto_summary'
  | 'clarification'
  | 'no_ready_documents';

export interface FlaggedClaimDetail {
  excerpt: string;
  severity: 'contradiction' | 'unverified';
  reason: string;
  citedIndices: number[];
}

export interface DecisionTrace {
  outcome: DecisionOutcome;
  rewrittenQuery?: string | null;
  scopeDocCount: number;
  chunksRetrieved: number;
  chunksCited: number;
  rerankerUsed: boolean;
  topRelevanceScore?: number | null;
  abstentionReason?: string | null;
  verification: {
    status: VerificationStatus;
    nliEnabled: boolean;
    flaggedClaims: FlaggedClaimDetail[];
  };
}

export interface RagTurnResult {
  content: string;
  citations: CitationItem[];
  citedDocumentIds: string[];
  abstained: boolean;
  unverified: boolean;
  contradictsSource: boolean;
  verificationReason: string | null;
  isAutoSummary: boolean;
  verificationStatus?: VerificationStatus;
  flaggedClaims?: FlaggedClaimDetail[];
  decisionTrace?: DecisionTrace | null;
}
