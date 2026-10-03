"use client";

import {
  FormEvent,
  useEffect,
  useState,
} from "react";
import {
  useParams,
  useRouter,
} from "next/navigation";

import {
  API_BASE_URL,
  Project,
} from "@/lib/api";


export default function ProjectDetailPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();

  const [project, setProject] =
    useState<Project | null>(null);

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadProject() {
      try {
        const response = await fetch(
          `${API_BASE_URL}/api/v1/projects/${params.id}`,
          {
            credentials: "include",
          }
        );

        if (response.status === 401) {
          router.replace("/login");
          return;
        }

        if (response.status === 404) {
          setError("Project not found.");
          return;
        }

        if (!response.ok) {
          setError("Unable to load project.");
          return;
        }

        const data: Project = await response.json();

        setProject(data);
        setName(data.name);
        setDescription(data.description ?? "");
      } catch {
        setError(
          "Unable to connect to the EvoMind API."
        );
      } finally {
        setLoading(false);
      }
    }

    loadProject();
  }, [params.id, router]);

  async function handleSave(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    setSaving(true);
    setError(null);

    try {
      const response = await fetch(
        `${API_BASE_URL}/api/v1/projects/${params.id}`,
        {
          method: "PATCH",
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

      if (!response.ok) {
        setError("Unable to update project.");
        return;
      }

      const data: Project = await response.json();

      setProject(data);
      setName(data.name);
      setDescription(data.description ?? "");
    } catch {
      setError(
        "Unable to connect to the EvoMind API."
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete() {
    const confirmed = window.confirm(
      "Delete this project? This action cannot be undone."
    );

    if (!confirmed) {
      return;
    }

    const response = await fetch(
      `${API_BASE_URL}/api/v1/projects/${params.id}`,
      {
        method: "DELETE",
        credentials: "include",
      }
    );

    if (response.status === 204) {
      router.push("/projects");
      return;
    }

    setError("Unable to delete project.");
  }

  if (loading) {
    return (
      <main className="mx-auto max-w-3xl p-8">
        Loading project...
      </main>
    );
  }

  if (!project) {
    return (
      <main className="mx-auto max-w-3xl p-8">
        {error ?? "Project not found."}
      </main>
    );
  }

  return (
    <main className="mx-auto max-w-3xl p-8">
      <div>
        <p className="text-sm text-gray-500">
          EvoMind Project
        </p>

        <h1 className="mt-1 text-3xl font-semibold">
          {project.name}
        </h1>

        <p className="mt-2 text-sm text-gray-600">
          Status: {project.status}
        </p>
      </div>

      <form
        onSubmit={handleSave}
        className="mt-8 space-y-6"
      >
        <div className="space-y-2">
          <label htmlFor="name">
            Name
          </label>

          <input
            id="name"
            value={name}
            onChange={(event) =>
              setName(event.target.value)
            }
            maxLength={200}
            required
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

        <div className="flex gap-3">
          <button
            type="submit"
            disabled={saving}
            className="rounded-md border px-4 py-2"
          >
            {saving
              ? "Saving..."
              : "Save changes"}
          </button>

          <button
            type="button"
            onClick={handleDelete}
            className="rounded-md border px-4 py-2"
          >
            Delete project
          </button>
        </div>
      </form>
    </main>
  );
}