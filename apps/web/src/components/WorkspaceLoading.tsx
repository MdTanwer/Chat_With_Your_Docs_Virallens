import { BrandDocumentIcon } from '@/components/icons';

/** Branded splash state displayed while validating the user's session cookie. */
export function WorkspaceLoading() {
  return (
    <main className="flex min-h-screen items-center justify-center bg-[#F8FAFC] px-4">
      <div className="flex flex-col items-center gap-3 rounded-2xl border border-slate-200/80 bg-white px-8 py-6 shadow-sm">
        <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-[#5046E5] to-[#4338CA] text-white shadow-sm shadow-indigo-500/25">
          <BrandDocumentIcon />
        </div>
        <div className="flex items-center gap-2 text-xs font-medium text-slate-600">
          <span
            aria-hidden="true"
            className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-[#5046E5] border-t-transparent"
          />
          <span>Preparing your workspace…</span>
        </div>
      </div>
    </main>
  );
}
