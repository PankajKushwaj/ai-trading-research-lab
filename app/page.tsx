"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";
import LoginGate from "@/components/LoginGate";
import LabWorkspace from "@/components/LabWorkspace";

export default function HomePage() {
  const [checking, setChecking] = useState(true);
  const [userId, setUserId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiFetch<{ authenticated: boolean; user_id: string }>("/api/auth/me")
      .then((res) => {
        if (active && res.authenticated) {
          setUserId(res.user_id);
        }
      })
      .catch(() => {
        if (active) setUserId(null);
      })
      .finally(() => {
        if (active) setChecking(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (checking) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#1E2028] text-sm text-[#B8BAC6]">
        Verifying session...
      </div>
    );
  }

  if (!userId) {
    return <LoginGate onSuccess={(uid) => setUserId(uid)} />;
  }

  return <LabWorkspace userId={userId} onLogout={() => setUserId(null)} />;
}
