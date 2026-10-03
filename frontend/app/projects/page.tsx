"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";

import {
  API_BASE_URL,
  Project,
} from "@/lib/api";


export default function ProjectsPage() {
  const router = useRouter();

  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadProjects() {
      try {
        const response = await fetch(
          `${API_BASE_URL}/api/v1/projects`,
          {
            credentials: "include",
          }
        );

        if (response.status === 401) {
          router.replace("/login");
          return;
        }

        if (!response.ok) {
          setError("Unable to load projects.");
          return;
        }

        const data: Project[] = await response.json();

        setProjects(data);
      } catch {
        setError(
          "Unable to connect to the EvoMind API."
        );
      } finally {
        setLoading(false);
      }
    }

    loadProjects();
  }, [router]);

  if (loading) {
    return (
      <main className="mx-auto max-w-5xl p-8">
        Loading projects...
      </main>
    );
  }

  return (
    <main className="mx-auto max-w-5xl p-8">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-sm text-gray-500">
            EvoMind
          </p>

          <h1 className="mt-1 text-3xl font-semibold">
            Projects
          </h1>

          <p className="mt-2 text-gray-600">
            Manage your machine-learning optimization projects.
          </p>
        </div>

        <Link
          href="/projects/new"
          className="rounded-md border px-4 py-2"
        >
          New project
        </Link>
      </div>

      {error && (
        <div className="mt-8 rounded-md border p-4">
          {error}
        </div>
      )}

      {!error && projects.length === 0 && (
        <div className="mt-8 rounded-xl border p-8">
          <h2 className="font-medium">
            No projects yet
          </h2>

          <p className="mt-2 text-sm text-gray-600">
            Create your first EvoMind project to begin.
          </p>
        </div>
      )}

      <div className="mt-8 grid gap-4">
        {projects.map((project) => (
          <Link
            key={project.id}
            href={`/projects/${project.id}`}
            className="rounded-xl border p-5"
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="text-lg font-medium">
                  {project.name}
                </h2>

                <p className="mt-2 text-sm text-gray-600">
                  {project.description ??
                    "No description provided."}
                </p>
              </div>

              <span className="text-sm">
                {project.status}
              </span>
            </div>
          </Link>
        ))}
      </div>
    </main>
  );
}