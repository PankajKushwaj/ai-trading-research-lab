"use client";

import React, { useState } from "react";
import { Lock, ShieldCheck } from "lucide-react";
import { apiFetch } from "@/lib/api";

interface LoginGateProps {
  onSuccess: (userId: string) => void;
}

export default function LoginGate({ onSuccess }: LoginGateProps) {
  const [userId, setUserId] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (!userId.trim() || !password) {
      setError("Please enter your User ID and password.");
      return;
    }
    setLoading(true);
    try {
      const res = await apiFetch<{ authenticated: boolean; user_id: string }>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ user_id: userId, password }),
      });
      if (res.authenticated) {
        onSuccess(res.user_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-[#1E2028] px-4">
      <div className="w-full max-w-md rounded-xl border border-[#454753] bg-[#2C2E39] p-8 shadow-2xl">
        <div className="flex items-center gap-3 mb-2">
          <div className="h-10 w-10 rounded-lg bg-[#D8125B] flex items-center justify-center">
            <Lock className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-white">AI Trading Research Lab</h1>
            <p className="text-xs font-semibold text-[#D8125B]">
              Forex &amp; Gold Terminal · Private Access Only
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-[#B8BAC6] mb-1.5">
              User ID
            </label>
            <input
              type="text"
              autoComplete="username"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="Enter authorized User ID"
              className="w-full rounded-lg border border-[#454753] bg-[#1E2028] px-3.5 py-2.5 text-sm text-white placeholder-[#7A7D8E] focus:border-[#D8125B] focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-[#B8BAC6] mb-1.5">
              Password
            </label>
            <input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter your private password"
              className="w-full rounded-lg border border-[#454753] bg-[#1E2028] px-3.5 py-2.5 text-sm text-white placeholder-[#7A7D8E] focus:border-[#D8125B] focus:outline-none"
            />
          </div>

          {error && (
            <div className="rounded-lg border border-[#EF4444]/60 bg-[#EF4444]/15 px-3.5 py-2.5 text-xs text-red-200">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-[#D8125B] hover:bg-[#b80e4c] disabled:opacity-60 py-2.5 text-sm font-semibold text-white transition-colors cursor-pointer"
          >
            {loading ? "Signing In..." : "Sign In"}
          </button>
        </form>

        <div className="mt-5 flex items-center gap-2 text-[11px] text-[#B8BAC6] border-t border-[#454753] pt-4">
          <ShieldCheck className="h-4 w-4 text-[#16A34A] shrink-0" />
          <span>Protected by Argon2id hashing, HttpOnly cookies, and rate limiting.</span>
        </div>
      </div>
    </div>
  );
}
