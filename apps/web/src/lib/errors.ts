import { ApiClientError } from '@/lib/api';

/** Extracts a user-friendly error message from API client errors or standard Error instances. */
export function getErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiClientError) {
    return err.message;
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return fallback;
}
