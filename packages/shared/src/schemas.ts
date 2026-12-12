import { z } from 'zod';

export const PASSWORD_MIN_LENGTH = 8;
export const PASSWORD_MAX_LENGTH = 128;

export const EmailSchema = z
  .string()
  .trim()
  .min(1, 'Email is required')
  .email('Enter a valid email address')
  .max(254, 'Email is too long')
  .transform((value) => value.toLowerCase());

export const PasswordSchema = z
  .string()
  .min(PASSWORD_MIN_LENGTH, `Password must be at least ${PASSWORD_MIN_LENGTH} characters`)
  .max(PASSWORD_MAX_LENGTH, `Password must be at most ${PASSWORD_MAX_LENGTH} characters`);

export const SignupPasswordSchema = PasswordSchema.refine(
  (value) => /[a-zA-Z]/.test(value) && /[^a-zA-Z\s]/.test(value),
  'Password must include at least one letter and one number or symbol'
);

export const LoginSchema = z.object({
  email: EmailSchema,
  password: PasswordSchema,
});

export const SignupSchema = z.object({
  email: EmailSchema,
  password: SignupPasswordSchema,
});

export type LoginInput = z.infer<typeof LoginSchema>;
export type SignupInput = z.infer<typeof SignupSchema>;

export const CONVERSATION_TITLE_MAX_LENGTH = 120;

export const CreateConversationSchema = z.object({
  title: z
    .string()
    .transform((value) => value.replace(/[\x00-\x1F\x7F-\x9F]/g, '').trim())
    .refine(
      (value) => value.length <= CONVERSATION_TITLE_MAX_LENGTH,
      `Title must be at most ${CONVERSATION_TITLE_MAX_LENGTH} characters`
    )
    .transform((value) => value || 'New Chat')
    .optional()
    .default('New Chat'),
});

export type CreateConversationInput = z.infer<typeof CreateConversationSchema>;

export const MAX_QUESTION_CHARS = 2000;
export const MAX_CHAT_DOCUMENT_IDS = 50;

export const ChatRequestSchema = z.object({
  question: z
    .string()
    .trim()
    .min(1, 'Question is required')
    .max(
      MAX_QUESTION_CHARS,
      `Question must be at most ${MAX_QUESTION_CHARS} characters`
    ),
  documentIds: z
    .array(z.string().uuid('Invalid document ID'))
    .max(MAX_CHAT_DOCUMENT_IDS)
    .optional(),
});

export type ChatRequestInput = z.infer<typeof ChatRequestSchema>;
