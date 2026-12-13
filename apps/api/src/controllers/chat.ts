import type { Request, Response } from 'express';
import { z } from 'zod';
import {
  ChatRequestSchema,
  type ChatStreamEventPayload,
  type CitationItem,
  type ConversationTurn,
  type DecisionTrace,
  type RagTurnResult,
} from '@repo/shared';
import { logger } from '../config/logger.ts';
import { withTenantDb } from '../db/tenant.ts';
import { AppError } from '../errors/AppError.ts';
import {
  ABSTENTION_RESPONSE,
  formatRetrievalAbstentionMessage,
  rewriteFollowUpQuery,
} from '../prompts/rag.ts';
import {
  getRecentActiveConversationTurns,
  incrementDailyMessageUsage,
  insertConversationMessage,
  touchConversation,
} from '../repositories/conversation.ts';
import { buildCitationsFromChunks, streamVerifiedRagAnswer } from '../services/rag.ts';
import { retrieveContext } from '../services/retrieval.ts';

const UuidParamSchema = z.string().uuid('Invalid conversation ID');

const NO_READY_DOCS_MESSAGE =
  'You do not have any ready documents in scope yet. Upload a PDF and wait for processing to finish.';

const STREAM_ABSTENTION_MESSAGE =
  'I could not find enough reliable evidence in your uploaded documents to answer that question.';

const DELETED_SOURCE_CONTENT =
  '[Answer removed because a source document was deleted]';

function waitForDrain(
  res: Response,
  signal?: AbortSignal
): Promise<boolean> {
  if (res.writableEnded || res.destroyed || signal?.aborted) {
    return Promise.resolve(false);
  }
  return new Promise<boolean>((resolve) => {
    const cleanup = () => {
      res.removeListener('drain', onDrain);
      res.removeListener('close', onStop);
      signal?.removeEventListener('abort', onStop);
    };
    const onDrain = () => {
      cleanup();
      resolve(!res.writableEnded && !res.destroyed && !signal?.aborted);
    };
    const onStop = () => {
      cleanup();
      resolve(false);
    };
    res.once('drain', onDrain);
    res.once('close', onStop);
    signal?.addEventListener('abort', onStop, { once: true });
  });
}

async function writeSseRaw(
  res: Response,
  chunk: string,
  signal?: AbortSignal
): Promise<boolean> {
  if (res.writableEnded || res.destroyed || signal?.aborted) {
    return false;
  }
  try {
    const ok = res.write(chunk);
    if (!ok) {
      return await waitForDrain(res, signal);
    }
    return true;
  } catch {
    return false;
  }
}

async function writeSseEvent(
  res: Response,
  event: string,
  payload: ChatStreamEventPayload,
  signal?: AbortSignal
): Promise<boolean> {
  return writeSseRaw(
    res,
    `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`,
    signal
  );
}

function formatAutoSummaryText(
  title: string,
  summary: string | null,
  topics: string[]
): string {
  const parts = [`**Summary — ${title}**`];
  if (summary?.trim()) {
    parts.push(summary.trim());
  }
  if (topics.length > 0) {
    parts.push(`**Key topics:** ${topics.join(', ')}`);
  }
  return parts.join('\n\n');
}

function collectReferencedDocumentIds(
  citedDocumentIds: string[],
  citations: CitationItem[]
): string[] {
  const ids = new Set<string>(citedDocumentIds);
  for (const cit of citations) {
    if (cit.documentId) {
      ids.add(cit.documentId);
    }
  }
  return [...ids];
}

/**
 * 3-Phase SSE Streaming Chat Controller (`POST /api/conversations/:id/chat`):
 * - Phase 1: Short tenant DB transaction to verify ownership + load active history (released immediately).
 * - Phase 2: Query rewrite, hybrid/rerank retrieval, streamed LLM + NLI verification (0 DB connections held).
 * - Phase 3: Short tenant DB transaction to validate source lifecycle, persist turns + usage,
 *   and emit the terminal `done` (or mid-stream deletion correction) event before closing.
 */
export async function chatHandler(req: Request, res: Response): Promise<void> {
  if (!req.user) {
    throw AppError.unauthorized('Authentication required', 'AUTH_REQUIRED');
  }

  const userId = req.user.id;
  const conversationId = UuidParamSchema.parse(req.params.id);
  const { question, documentIds } = ChatRequestSchema.parse(req.body ?? {});
  const reqLog = req.log ?? logger;

  // Phase 1: Verify conversation ownership & load non-deleted history, then release connection.
  const history = await withTenantDb<ConversationTurn[] | null>(
    userId,
    async (client) => {
      const convRes = await client.query<{ id: string }>(
        `SELECT id
         FROM conversations
         WHERE id = $1 AND user_id = $2
         LIMIT 1`,
        [conversationId, userId]
      );
      if (!convRes.rows[0]) {
        return null;
      }
      return getRecentActiveConversationTurns(client, userId, conversationId, 6);
    }
  );

  if (history === null) {
    throw AppError.notFound('Conversation not found', 'CONVERSATION_NOT_FOUND');
  }

  // Phase 2: Enter SSE mode with ZERO database connections held.
  res.status(200);
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();

  const abortController = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) {
      abortController.abort();
    }
  });

  let turnResult: RagTurnResult | null = null;

  try {
    const searchQuery = await rewriteFollowUpQuery(question, history, {
      signal: abortController.signal,
    });
    const rewrittenQuery =
      searchQuery.trim().toLowerCase() !== question.trim().toLowerCase()
        ? searchQuery.trim()
        : null;
    const outcome = await retrieveContext({
      userId,
      query: searchQuery,
      documentIds,
    });

    if (abortController.signal.aborted || res.destroyed) {
      return;
    }

    if (outcome.kind === 'no_ready_documents') {
      const trace: DecisionTrace = {
        outcome: 'no_ready_documents',
        rewrittenQuery,
        scopeDocCount: 0,
        chunksRetrieved: 0,
        chunksCited: 0,
        rerankerUsed: false,
        abstentionReason: NO_READY_DOCS_MESSAGE,
        verification: {
          status: 'skipped',
          nliEnabled: false,
          flaggedClaims: [],
        },
      };
      turnResult = {
        content: NO_READY_DOCS_MESSAGE,
        citations: [],
        citedDocumentIds: [],
        abstained: true,
        unverified: false,
        contradictsSource: false,
        verificationReason: null,
        isAutoSummary: false,
        decisionTrace: trace,
      };
      await writeSseEvent(
        res,
        'abstained',
        {
          type: 'abstained',
          content: NO_READY_DOCS_MESSAGE,
          abstained: true,
          citations: [],
          decisionTrace: trace,
        },
        abortController.signal
      );
    } else if (outcome.kind === 'multi_doc_summary_clarify') {
      const titles = outcome.documents.map((d) => `- ${d.title}`).join('\n');
      const clarifyContent = `You have multiple documents in scope. Please select the document you want summarized in the sidebar:\n\n${titles}`;
      const trace: DecisionTrace = {
        outcome: 'clarification',
        rewrittenQuery,
        scopeDocCount: outcome.documents.length,
        chunksRetrieved: 0,
        chunksCited: 0,
        rerankerUsed: false,
        verification: {
          status: 'skipped',
          nliEnabled: false,
          flaggedClaims: [],
        },
      };
      turnResult = {
        content: clarifyContent,
        citations: [],
        citedDocumentIds: [],
        abstained: false,
        unverified: false,
        contradictsSource: false,
        verificationReason: null,
        isAutoSummary: false,
        decisionTrace: trace,
      };
      await writeSseEvent(
        res,
        'delta',
        {
          type: 'delta',
          delta: clarifyContent,
          isAutoSummary: false,
          citations: [],
        },
        abortController.signal
      );
    } else if (outcome.kind === 'single_doc_summary') {
      const summaryContent = formatAutoSummaryText(
        outcome.document.title,
        outcome.document.summary,
        outcome.document.topics
      );
      const trace: DecisionTrace = {
        outcome: 'auto_summary',
        rewrittenQuery,
        scopeDocCount: 1,
        chunksRetrieved: 0,
        chunksCited: 0,
        rerankerUsed: false,
        verification: {
          status: 'skipped',
          nliEnabled: false,
          flaggedClaims: [],
        },
      };
      turnResult = {
        content: summaryContent,
        citations: [],
        citedDocumentIds: [outcome.document.id],
        abstained: false,
        unverified: false,
        contradictsSource: false,
        verificationReason: null,
        isAutoSummary: true,
        decisionTrace: trace,
      };
      await writeSseEvent(
        res,
        'delta',
        {
          type: 'delta',
          delta: summaryContent,
          isAutoSummary: true,
          citations: [],
        },
        abortController.signal
      );
    } else if (outcome.kind === 'abstain') {
      const fallbackText =
        outcome.reason && outcome.reason.trim().length > 0
          ? STREAM_ABSTENTION_MESSAGE
          : ABSTENTION_RESPONSE;
      const reasonText = formatRetrievalAbstentionMessage(
        question,
        fallbackText
      );
      const trace: DecisionTrace = {
        outcome: 'abstained',
        rewrittenQuery,
        scopeDocCount: outcome.scopeDocCount ?? (documentIds?.length ?? 0),
        chunksRetrieved: 0,
        chunksCited: 0,
        rerankerUsed: outcome.maxRerankScore > 0,
        topRelevanceScore:
          outcome.maxRerankScore > 0
            ? outcome.maxRerankScore
            : outcome.maxCosineSimilarity,
        abstentionReason:
          outcome.reason?.trim() ||
          'Retrieved passages did not meet confidence thresholds.',
        verification: {
          status: 'skipped',
          nliEnabled: false,
          flaggedClaims: [],
        },
      };
      turnResult = {
        content: reasonText,
        citations: [],
        citedDocumentIds: [],
        abstained: true,
        unverified: false,
        contradictsSource: false,
        verificationReason: outcome.reason,
        isAutoSummary: false,
        decisionTrace: trace,
      };
      await writeSseEvent(
        res,
        'abstained',
        {
          type: 'abstained',
          content: reasonText,
          abstained: true,
          citations: [],
          decisionTrace: trace,
        },
        abortController.signal
      );
    } else {
      let runningUnverified = false;
      let runningContradicts = false;
      let contradictionReason: string | undefined;
      let firstUnverifiedReason: string | undefined;
      const runningCitedSet = new Set<number>();

      turnResult = await streamVerifiedRagAnswer({
        question,
        chunks: outcome.chunks,
        history,
        signal: abortController.signal,
        onUnit: async (unit) => {
          if (abortController.signal.aborted || res.destroyed) return;

          if (unit.unverified) {
            runningUnverified = true;
            if (!firstUnverifiedReason && unit.reason) {
              firstUnverifiedReason = unit.reason;
            }
          }
          if (unit.contradictsSource) {
            runningContradicts = true;
            if (!contradictionReason && unit.reason) {
              contradictionReason = unit.reason;
            }
          }

          let citationsAdded = false;
          for (const idx of unit.citedIndices) {
            if (!runningCitedSet.has(idx)) {
              runningCitedSet.add(idx);
              citationsAdded = true;
            }
          }

          await writeSseEvent(
            res,
            'delta',
            {
              type: 'delta',
              delta: unit.text,
              unverified: runningUnverified,
              contradictsSource: runningContradicts,
              verificationReason: contradictionReason ?? firstUnverifiedReason,
            },
            abortController.signal
          );

          if (citationsAdded) {
            await writeSseEvent(
              res,
              'citations',
              {
                type: 'citations',
                citations: buildCitationsFromChunks(
                  outcome.chunks,
                  [...runningCitedSet].sort((a, b) => a - b)
                ),
              },
              abortController.signal
            );
          }
        },
      });

      if (abortController.signal.aborted || res.destroyed) {
        return;
      }

      const fallbackStatus = turnResult.abstained
        ? 'skipped'
        : turnResult.contradictsSource
          ? 'contradicts_source'
          : turnResult.unverified
            ? 'unverified'
            : 'verified';
      const verificationStatus = turnResult.verificationStatus ?? fallbackStatus;

      const contextTrace: DecisionTrace = {
        outcome: turnResult.abstained ? 'abstained' : 'answered',
        rewrittenQuery,
        scopeDocCount:
          outcome.scopeDocCount ??
          new Set(outcome.chunks.map((c) => c.documentId)).size,
        chunksRetrieved: outcome.chunks.length,
        chunksCited: turnResult.citations.length,
        rerankerUsed: outcome.rerankerUsed,
        topRelevanceScore: outcome.rerankerUsed
          ? outcome.maxRerankScore
          : outcome.maxCosineSimilarity,
        ...(turnResult.abstained
          ? {
              abstentionReason:
                turnResult.verificationReason ??
                'Model determined the retrieved passages did not contain sufficient evidence.',
            }
          : {}),
        verification: {
          status: verificationStatus,
          nliEnabled: verificationStatus !== 'skipped',
          flaggedClaims: turnResult.flaggedClaims ?? [],
        },
      };
      turnResult = { ...turnResult, decisionTrace: contextTrace };

      if (turnResult.abstained) {
        await writeSseEvent(
          res,
          'abstained',
          {
            type: 'abstained',
            content: turnResult.content,
            abstained: true,
            citations: [],
            decisionTrace: contextTrace,
          },
          abortController.signal
        );
      } else {
        await writeSseEvent(
          res,
          'citations',
          {
            type: 'citations',
            citations: turnResult.citations,
          },
          abortController.signal
        );
      }
    }
  } catch (err) {
    if (abortController.signal.aborted || res.destroyed) {
      return;
    }
    const safeMsg =
      err instanceof AppError
        ? err.message
        : 'Failed to generate response. Please try again.';
    reqLog.error({ err, userId, conversationId }, 'Chat SSE streaming failed');
    await writeSseEvent(res, 'error', {
      type: 'error',
      status: 'failed',
      error: safeMsg,
    });
    if (!res.writableEnded && !res.destroyed) {
      res.end();
    }
    return;
  }

  if (abortController.signal.aborted || res.destroyed || !turnResult) {
    return;
  }

  // Phase 3: Persist turns & daily_usage BEFORE sending terminal done / [DONE].
  const finalTurn = turnResult;
  let contentToBroadcast = finalTurn.content;
  let citationsToBroadcast = finalTurn.citations;
  let sourceDeleted = false;
  let decisionTraceToBroadcast: DecisionTrace | null =
    finalTurn.decisionTrace ?? null;

  if (finalTurn.content.length > 0) {
    try {
      await withTenantDb(userId, async (client) => {
        const referencedDocIds = collectReferencedDocumentIds(
          finalTurn.citedDocumentIds,
          finalTurn.citations
        );
        let citedDocIdsToSave = [...referencedDocIds];

        if (referencedDocIds.length > 0) {
          const deletedRes = await client.query<{ id: string }>(
            `SELECT id
             FROM documents
             WHERE id = ANY($1::uuid[])
               AND user_id = $2
               AND deleted_at IS NOT NULL`,
            [referencedDocIds, userId]
          );
          const deletedSet = new Set(deletedRes.rows.map((r) => r.id));
          if (deletedSet.size > 0) {
            sourceDeleted = true;
            decisionTraceToBroadcast = null;
            contentToBroadcast = DELETED_SOURCE_CONTENT;
            citationsToBroadcast = finalTurn.citations.map((cit) =>
              cit.documentId && deletedSet.has(cit.documentId)
                ? {
                    ...cit,
                    sourceDeleted: true,
                    documentTitle: 'Deleted document',
                    excerpt: '[Source deleted]',
                  }
                : cit
            );
            citedDocIdsToSave = citedDocIdsToSave.filter(
              (id) => !deletedSet.has(id)
            );
          }
        }

        await insertConversationMessage(client, {
          conversationId,
          userId,
          role: 'user',
          content: question,
        });

        await insertConversationMessage(client, {
          conversationId,
          userId,
          role: 'assistant',
          content: contentToBroadcast,
          abstained: finalTurn.abstained,
          sourceDeleted,
          unverified: sourceDeleted ? false : finalTurn.unverified,
          contradictsSource: sourceDeleted ? false : finalTurn.contradictsSource,
          verificationReason: sourceDeleted
            ? null
            : finalTurn.verificationReason,
          isAutoSummary: finalTurn.isAutoSummary,
          decisionTrace: decisionTraceToBroadcast,
          citedDocumentIds: citedDocIdsToSave,
          citations: citationsToBroadcast,
        });

        await touchConversation(
          client,
          userId,
          conversationId,
          sourceDeleted ? 'Chat (source deleted)' : question.slice(0, 80)
        );
        await incrementDailyMessageUsage(client, userId);
      });

      reqLog.info(
        {
          userId,
          conversationId,
          abstained: finalTurn.abstained,
          sourceDeleted,
          unverified: finalTurn.unverified,
          contradictsSource: finalTurn.contradictsSource,
          isAutoSummary: finalTurn.isAutoSummary,
          citationCount: citationsToBroadcast.length,
        },
        'Chat turn completed'
      );
    } catch (err) {
      reqLog.error(
        { err, userId, conversationId },
        'Failed to persist completed chat turn'
      );
      await writeSseEvent(res, 'error', {
        type: 'error',
        status: 'failed',
        error: 'Failed to save conversation turn. Please try again.',
      });
      if (!res.writableEnded && !res.destroyed) {
        res.end();
      }
      return;
    }
  }

  // Emit standardized terminal done event (with mid-stream deletion correction if triggered)
  await writeSseEvent(
    res,
    'done',
    {
      type: 'done',
      status: 'completed',
      ...(sourceDeleted ? { content: contentToBroadcast } : {}),
      citations: citationsToBroadcast,
      abstained: finalTurn.abstained,
      sourceDeleted,
      unverified: sourceDeleted ? false : finalTurn.unverified,
      contradictsSource: sourceDeleted ? false : finalTurn.contradictsSource,
      verificationReason: sourceDeleted
        ? undefined
        : (finalTurn.verificationReason ?? undefined),
      isAutoSummary: finalTurn.isAutoSummary,
      decisionTrace: decisionTraceToBroadcast,
    },
    abortController.signal
  );

  await writeSseRaw(res, 'data: [DONE]\n\n', abortController.signal);
  if (!res.writableEnded && !res.destroyed) {
    res.end();
  }
}
