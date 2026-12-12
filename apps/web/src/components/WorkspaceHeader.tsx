'use client';

import type { WorkspaceHeaderProps } from '@repo/shared';
import { BrandDocumentIcon, SignOutIcon } from '@/components/icons';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';

export type { WorkspaceHeaderProps };

/** Top workspace navigation bar with user pill, sign out action, and dismissible error alert. */
export function WorkspaceHeader({
  userEmail,
  loggingOut,
  error,
  onLogout,
  onDismissError,
}: WorkspaceHeaderProps) {
  const userInitial = (userEmail[0] ?? 'U').toUpperCase();

  return (
    <>
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200/80 bg-white px-4 sm:px-6">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-[#5046E5] to-[#4338CA] text-white shadow-sm shadow-indigo-500/20">
            <BrandDocumentIcon />
          </div>
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold tracking-tight text-slate-900">
              Chat With Your Documents
            </span>
            <Badge tone="indigo" className="hidden sm:inline-flex">
              Private RAG
            </Badge>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="hidden items-center gap-2 rounded-full border border-slate-200/80 bg-slate-50/80 py-1 pr-3 pl-1 sm:flex">
            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-100 text-[11px] font-semibold text-[#5046E5]">
              {userInitial}
            </span>
            <span className="max-w-48 truncate text-xs font-medium text-slate-600">
              {userEmail}
            </span>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            loading={loggingOut}
            onClick={() => void onLogout()}
            className="text-slate-600"
          >
            {!loggingOut && <SignOutIcon className="h-3.5 w-3.5" />}
            <span>Sign out</span>
          </Button>
        </div>
      </header>

      {error && (
        <div
          role="alert"
          className="flex items-center justify-between border-b border-rose-200 bg-rose-50 px-4 py-2 text-xs font-medium text-rose-700 sm:px-6"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={onDismissError}
            className="ml-4 font-semibold text-rose-800 hover:underline"
          >
            Dismiss
          </button>
        </div>
      )}
    </>
  );
}
