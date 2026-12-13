'use client';

import { useCallback, useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import type { AuthMeResponse } from '@repo/shared';
import { api } from '@/lib/api';

/** Manages authenticated session state, quota refreshes, and logout navigation. */
export function useWorkspaceSession() {
  const router = useRouter();
  const [session, setSession] = useState<AuthMeResponse | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [loggingOut, setLoggingOut] = useState(false);

  const refreshQuotas = useCallback(async () => {
    try {
      const me = await api.auth.me();
      setSession(me);
    } catch {
      // ignore transient quota refresh errors
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const me = await api.auth.me();
        if (active) {
          setSession(me);
        }
      } catch {
        if (active) {
          router.replace('/login');
        }
      } finally {
        if (active) {
          setAuthLoading(false);
        }
      }
    }

    void init();
    return () => {
      active = false;
    };
  }, [router]);

  const logout = useCallback(async () => {
    setLoggingOut(true);
    try {
      await api.auth.logout();
      router.replace('/login');
      router.refresh();
    } finally {
      setLoggingOut(false);
    }
  }, [router]);

  const handleUnauthorized = useCallback(() => {
    setSession(null);
    router.replace('/login');
  }, [router]);

  return {
    session,
    authLoading,
    loggingOut,
    refreshQuotas,
    logout,
    handleUnauthorized,
  };
}
