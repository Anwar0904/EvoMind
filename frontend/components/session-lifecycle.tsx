"use client";
import { useEffect } from "react";
import { loginDestination } from "@/lib/auth-navigation";

export default function SessionLifecycle() {
  useEffect(() => {
    const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("evomind-session");
    if (channel) channel.onmessage = event => {
      if (event.data === "logout") window.location.replace("/");
      if (event.data === "expired") window.location.replace(loginDestination(window.location.pathname + window.location.search, true));
    };
    const privatePage = () => !["/", "/login", "/register"].includes(window.location.pathname);
    const hide = () => { if (privatePage()) document.documentElement.style.visibility = "hidden"; };
    const restore = (event: PageTransitionEvent) => {
      if (event.persisted && privatePage()) window.location.reload();
      else document.documentElement.style.visibility = "";
    };
    window.addEventListener("pagehide", hide);
    window.addEventListener("pageshow", restore);
    return () => { channel?.close(); window.removeEventListener("pagehide", hide); window.removeEventListener("pageshow", restore); };
  }, []);
  return null;
}
