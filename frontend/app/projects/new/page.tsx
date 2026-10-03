"use client";

import {
  FormEvent,
  useState,
} from "react";
import { useRouter } from "next/navigation";

import { API_BASE_URL } from "@/lib/api";


export default function NewProjectPage() {
  const router = useRouter();

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects`,
        {
          method: "POST",
          credentials: "include",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            name,
            description:
              description.trim() || null,
          }),
        }
      );

      if (response.status === 401) {
        router.replace("/login");
        return;
      }

      if (!response.ok) {
        const data = await response.json();

        setError(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to create project."
        );

        return;
      }

      const project = await response.json();

      router.push(
        `/projects/${project.id}`
      );
    } catch {
      setError(
        "Unable to connect to the EvoMind API."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="mx-auto max-w-2xl p-8">
      <div>
        <p className="text-sm text-gray-500">
          EvoMind
        </p>

        <h1 className="mt-1 text-3xl font-semibold">
          Create project
        </h1>
      </div>

      <form
        onSubmit={handleSubmit}
        className="mt-8 space-y-6"
      >
        <div className="space-y-2">
          <label htmlFor="name">
            Project name
          </label>

          <input
            id="name"
            value={name}
            onChange={(event) =>
              setName(event.target.value)
            }
            required
            maxLength={200}
            className="w-full rounded-md border p-3"
          />
        </div>

        <div className="space-y-2">
          <label htmlFor="description">
            Description
          </label>

          <textarea
            id="description"
            value={description}
            onChange={(event) =>
              setDescription(event.target.value)
            }
            maxLength={2000}
            rows={6}
            className="w-full rounded-md border p-3"
          />
        </div>

        {error && (
          <p className="text-sm">
            {error}
          </p>
        )}

        <button
          type="submit"
          disabled={loading}
          className="rounded-md border px-4 py-3"
        >
          {loading
            ? "Creating..."
            : "Create project"}
        </button>
      </form>
    </main>
  );
}