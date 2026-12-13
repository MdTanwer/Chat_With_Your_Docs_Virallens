'use client';

import { useEffect, type ReactNode } from 'react';
import { CloseIcon } from '@/components/icons';

export interface DrawerProps {
  open: boolean;
  title: string;
  onClose: () => void;
  widthClassName?: string;
  children: ReactNode;
}

/** Custom reusable Tailwind Drawer primitive with Escape and backdrop dismissal. */
export function Drawer({
  open,
  title,
  onClose,
  widthClassName = 'max-w-md',
  children,
}: DrawerProps) {
  useEffect(() => {
    if (!open) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        onClose();
      }
    }
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-slate-950/40 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        className={`flex h-full w-full ${widthClassName} flex-col border-l border-slate-200/90 bg-white shadow-2xl shadow-slate-900/15`}
      >
        <div className="flex items-center justify-between border-b border-slate-200/80 px-5 py-4">
          <h2 className="text-sm font-semibold tracking-tight text-slate-900">
            {title}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close drawer"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
          >
            <CloseIcon />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-5">{children}</div>
      </div>
    </div>
  );
}
