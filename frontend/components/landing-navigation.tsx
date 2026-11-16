"use client";

import { useState } from "react";
import type { User } from "@/lib/api";

const links = [
  { label: "Overview", href: "#top" },
  { label: "Workflow", href: "#workflow" },
  { label: "Research", href: "#research" },
  { label: "Methodology", href: "#methodology" },
] as const;

function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <path d="M8 11.5 20 5l12 6.5v14L20 32l-12-6.5v-14Z" stroke="currentColor" strokeWidth="1.4" />
      <path d="m8.5 12 11.5 6.5L31.5 12M20 18.5V32M13 15l7 4 7-4" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="20" cy="18.5" r="2.4" fill="#17191F" stroke="#E3B45D" strokeWidth="1.4" />
      <circle cx="8" cy="11.5" r="1.8" fill="#7186FF" />
      <circle cx="32" cy="11.5" r="1.8" fill="#7186FF" />
    </svg>
  );
}

export default function LandingNavigation({ user }: { user: User | null }) {
  const [open, setOpen] = useState(false);

  return (
    <header className="landing-header">
      <div className="landing-header-inner">
        <a className="landing-brand" href="#top" aria-label="EvoMind overview">
          <BrandMark />
          <span>Evo<span className="brand-mind">Mind</span></span>
        </a>

        <nav className="desktop-nav" aria-label="Main navigation">
          {links.map((link) => <a key={link.href} href={link.href}>{link.label}</a>)}
        </nav>

        <div className="header-actions">
          <a className="header-account" href={user ? "/projects" : "/login"}>{user ? "Open workspace" : "Sign in"}</a>
          <a className="header-cta" href="#framework">Explore the framework <span aria-hidden="true">↗</span></a>
        </div>

        <button className="mobile-menu-toggle" type="button" aria-expanded={open} aria-controls="mobile-navigation" onClick={() => setOpen((value) => !value)}>
          <span>{open ? "Close" : "Menu"}</span>
          <span className={`menu-glyph${open ? " is-open" : ""}`} aria-hidden="true"><i /><i /></span>
        </button>
      </div>
      <div id="mobile-navigation" className={`mobile-nav${open ? " is-open" : ""}`} hidden={!open}>
        <nav aria-label="Mobile navigation">
          {links.map((link) => <a key={link.href} href={link.href} onClick={() => setOpen(false)}>{link.label}<span aria-hidden="true">↘</span></a>)}
          <a className="mobile-account" href={user ? "/projects" : "/login"}>{user ? "Open workspace" : "Sign in"}<span aria-hidden="true">↗</span></a>
          <a className="mobile-framework-link" href="#framework" onClick={() => setOpen(false)}>Explore the framework<span aria-hidden="true">↘</span></a>
        </nav>
      </div>
    </header>
  );
}
