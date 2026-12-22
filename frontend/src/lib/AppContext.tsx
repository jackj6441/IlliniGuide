import { createContext, useContext, useEffect, useMemo, useState } from "react";
import { fetchMeta } from "./api";
import type { Meta } from "./types";

type AppState = {
  meta: Meta | null;
  metaError: string | null;
  completedCourses: string[];
  setCompletedCourses: (ids: string[]) => void;
  debug: boolean;
};

const STORAGE_KEY = "illiniguide.completedCourses";
const AppContext = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [completedCourses, setCompletedCourses] = useState(loadCompleted);
  // Read once: client-side navigation drops the query string.
  const [debugRequested] = useState(
    () => new URLSearchParams(window.location.search).get("debug") === "1",
  );

  useEffect(() => {
    fetchMeta().then(setMeta, (err: Error) => setMetaError(err.message));
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(completedCourses));
    } catch {
      // Storage can be blocked; the list then lasts for this visit only.
    }
  }, [completedCourses]);

  const value = useMemo(
    () => ({
      meta,
      metaError,
      completedCourses,
      setCompletedCourses,
      debug: debugRequested && (meta?.debug_available ?? false),
    }),
    [meta, metaError, completedCourses, debugRequested],
  );
  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppState {
  const value = useContext(AppContext);
  if (!value) throw new Error("useApp must be used inside AppProvider");
  return value;
}

function loadCompleted(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? saved.filter((id) => typeof id === "string") : [];
  } catch {
    return [];
  }
}
