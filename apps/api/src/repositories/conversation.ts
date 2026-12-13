import type { PoolClient } from 'pg';
import type {
  ChatMessage,
  CitationItem,
  ConversationRow,
  ConversationSummary,
  ConversationTurn,
  CreateMessageParams,
  DecisionTrace,
  MessageRow,
} from '@repo/shared';
import { withTenantDb } from '../db/tenant.ts';
import { AppError } from '../errors/AppError.ts';

function toConversationSummary(row: ConversationRow): ConversationSummary {
  return {
    id: row.id,
    title: row.title,
    createdAt: row.created_at.toISOString(),
    updatedAt: row.updated_at.toISOString(),
  };
}

function parseCitations(raw: unknown): CitationItem[] {
  if (Array.isArray(raw)) {
    return raw as CitationItem[];
  }
  if (typeof raw === 'string') {
    try {
      const parsed: unknown = JSON.parse(raw);
      return Array.isArray(parsed) ? (parsed as CitationItem[]) : [];
    } catch {
      return [];
    }
  }
  return [];
}

function parseDecisionTrace(raw: unknown): DecisionTrace | null {
  if (!raw) return null;
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    return raw as DecisionTrace;
  }
  if (typeof raw === 'string') {
    try {
      const parsed: unknown = JSON.parse(raw);
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
        ? (parsed as DecisionTrace)
        : null;
    } catch {
      return null;
    }
  }
  return null;
}

function toChatMessage(row: MessageRow): ChatMessage {
  return {
    id: row.id,
    conversationId: row.conversation_id,
    role: row.role,
    content: row.content,
    abstained: row.abstained,
    sourceDeleted: row.source_deleted,
    unverified: row.unverified,
    contradictsSource: row.contradicts_source,
    verificationReason: row.verification_reason,
    isAutoSummary: row.is_auto_summary,
    decisionTrace: parseDecisionTrace(row.decision_trace),
    citations: parseCitations(row.citations),
    createdAt: row.created_at.toISOString(),
  };
}

export async function listConversations(
  userId: string,
  limit = 100
): Promise<ConversationSummary[]> {
  const safeLimit = Math.max(1, Math.min(200, Math.floor(limit)));
  return withTenantDb(userId, async (client) => {
    const { rows } = await client.query<ConversationRow>(
      `SELECT id, title, created_at, updated_at
       FROM conversations
       WHERE user_id = $1
       ORDER BY updated_at DESC, created_at DESC
       LIMIT $2`,
      [userId, safeLimit]
    );
    return rows.map(toConversationSummary);
  });
}

export async function createConversation(
  userId: string,
  title = 'New Chat'
): Promise<ConversationSummary> {
  const safeTitle = title.trim() || 'New Chat';
  return withTenantDb(userId, async (client) => {
    const { rows } = await client.query<ConversationRow>(
      `INSERT INTO conversations (user_id, title)
       VALUES ($1, $2)
       RETURNING id, title, created_at, updated_at`,
      [userId, safeTitle]
    );
    const row = rows[0];
    if (!row) {
      throw AppError.internal('Failed to create conversation');
    }
    return toConversationSummary(row);
  });
}

export async function getConversationById(
  userId: string,
  conversationId: string
): Promise<ConversationSummary | null> {
  return withTenantDb(userId, async (client) => {
    const { rows } = await client.query<ConversationRow>(
      `SELECT id, title, created_at, updated_at
       FROM conversations
       WHERE id = $1 AND user_id = $2
       LIMIT 1`,
      [conversationId, userId]
    );
    return rows[0] ? toConversationSummary(rows[0]) : null;
  });
}

export async function getConversationMessages(
  userId: string,
  conversationId: string
): Promise<ChatMessage[] | null> {
  return withTenantDb(userId, async (client) => {
    const ownerRes = await client.query<{ id: string }>(
      `SELECT id
       FROM conversations
       WHERE id = $1 AND user_id = $2
       LIMIT 1`,
      [conversationId, userId]
    );
    if (!ownerRes.rows[0]) {
      return null;
    }

    const { rows } = await client.query<MessageRow>(
      `SELECT
         id, conversation_id, role, content, abstained, source_deleted,
         unverified, contradicts_source, verification_reason, is_auto_summary,
         decision_trace, citations, created_at
       FROM messages
       WHERE conversation_id = $1 AND user_id = $2
       ORDER BY created_at ASC, CASE WHEN role = 'assistant' THEN 1 ELSE 0 END ASC, id ASC`,
      [conversationId, userId]
    );
    return rows.map(toChatMessage);
  });
}

export async function deleteConversation(
  userId: string,
  conversationId: string
): Promise<boolean> {
  return withTenantDb(userId, async (client) => {
    const { rowCount } = await client.query<{ id: string }>(
      `DELETE FROM conversations
       WHERE id = $1 AND user_id = $2
       RETURNING id`,
      [conversationId, userId]
    );
    return Boolean(rowCount && rowCount > 0);
  });
}

/** Inserts a user or assistant message inside an active tenant-scoped transaction. */
export async function insertConversationMessage(
  client: PoolClient,
  params: CreateMessageParams
): Promise<ChatMessage> {
  const { rows } = await client.query<MessageRow>(
    `INSERT INTO messages (
       conversation_id, user_id, role, content, abstained, source_deleted,
       unverified, contradicts_source, verification_reason, is_auto_summary,
       decision_trace, cited_document_ids, citations, created_at
     ) VALUES (
       $1, $2, $3, $4, $5, $6,
       $7, $8, $9, $10,
       $11::jsonb, $12::uuid[], $13::jsonb, clock_timestamp()
     )
     RETURNING
       id, conversation_id, role, content, abstained, source_deleted,
       unverified, contradicts_source, verification_reason, is_auto_summary,
       decision_trace, citations, created_at`,
    [
      params.conversationId,
      params.userId,
      params.role,
      params.content,
      params.abstained ?? false,
      params.sourceDeleted ?? false,
      params.unverified ?? false,
      params.contradictsSource ?? false,
      params.verificationReason ?? null,
      params.isAutoSummary ?? false,
      params.decisionTrace ? JSON.stringify(params.decisionTrace) : null,
      params.citedDocumentIds ?? [],
      JSON.stringify(params.citations ?? []),
    ]
  );
  const row = rows[0];
  if (!row) {
    throw AppError.internal('Failed to persist conversation message');
  }
  return toChatMessage(row);
}

/** Updates conversation activity timestamp and sets an auto-title if still default `'New Chat'`. */
export async function touchConversation(
  client: PoolClient,
  userId: string,
  conversationId: string,
  autoTitle?: string
): Promise<void> {
  const cleanTitle = autoTitle?.replace(/[\x00-\x1F\x7F-\x9F]/g, '').trim().slice(0, 120);
  if (cleanTitle) {
    await client.query(
      `UPDATE conversations
       SET updated_at = NOW(),
           title = CASE WHEN title = 'New Chat' THEN $3 ELSE title END
       WHERE id = $1 AND user_id = $2`,
      [conversationId, userId, cleanTitle]
    );
    return;
  }

  await client.query(
    `UPDATE conversations
     SET updated_at = NOW()
     WHERE id = $1 AND user_id = $2`,
    [conversationId, userId]
  );
}

/**
 * Fetches recent conversation turns strictly excluding messages tied to deleted sources
 * (`source_deleted = FALSE`) and prior abstentions (`abstained = FALSE`), returned in
 * chronological order for follow-up rewriting and RAG grounding.
 */
export async function getRecentActiveConversationTurns(
  client: PoolClient,
  userId: string,
  conversationId: string,
  limit = 6
): Promise<ConversationTurn[]> {
  const safeLimit = Math.max(1, Math.min(20, Math.floor(limit)));
  const { rows } = await client.query<{
    role: 'user' | 'assistant';
    content: string;
  }>(
    `SELECT role, content
     FROM messages
     WHERE conversation_id = $1
       AND user_id = $2
       AND source_deleted = FALSE
       AND abstained = FALSE
     ORDER BY created_at DESC, CASE WHEN role = 'assistant' THEN 1 ELSE 0 END DESC, id DESC
     LIMIT $3`,
    [conversationId, userId, safeLimit]
  );
  return rows.reverse();
}

/** Increments today's daily message counter for the tenant and returns the updated count. */
export async function incrementDailyMessageUsage(
  client: PoolClient,
  userId: string
): Promise<number> {
  const { rows } = await client.query<{ message_count: number }>(
    `INSERT INTO daily_usage (user_id, usage_date, message_count)
     VALUES ($1, CURRENT_DATE, 1)
     ON CONFLICT (user_id, usage_date)
     DO UPDATE SET message_count = daily_usage.message_count + 1
     RETURNING message_count`,
    [userId]
  );
  return rows[0]?.message_count ?? 1;
}
