"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

import {
  API_BASE_URL,
  User,
} from "@/lib/api";


export default function AccountPage() {
  const router = useRouter();

  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadUser() {
      try {
        const response = await fetch(
          `${API_BASE_URL}/api/v1/auth/me`,
          {
            credentials: "include",
          }
        );

        if (!response.ok) {
          router.replace("/login");
          return;
        }

        const data: User = await response.json();

        setUser(data);
      } finally {
        setLoading(false);
      }
    }

    loadUser();
  }, [router]);

  async function logout() {
    await fetch(
      `${API_BASE_URL}/api/v1/auth/logout`,
      {
        method: "POST",
        credentials: "include",
      }
    );

    router.replace("/login");
  }

  if (loading) {
    return (
      <main className="p-8">
        Loading...
      </main>
    );
  }

  if (!user) {
    return null;
  }

  return (
    <main className="mx-auto max-w-3xl p-8">
      <p className="text-sm text-gray-500">
        EvoMind
      </p>

      <h1 className="mt-2 text-3xl font-semibold">
        Account
      </h1>

      <div className="mt-8 rounded-xl border p-5">
        <p>
          Signed in as
        </p>

        <p className="font-medium">
          {user.email}
        </p>
      </div>

      <button
        onClick={logout}
        className="mt-6 rounded-md border px-4 py-2"
      >
        Sign out
      </button>
    </main>
  );
}