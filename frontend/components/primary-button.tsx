import Link from "@/components/app-link";
import type { ReactNode } from "react";

type PrimaryButtonProps = {
  href?: string;
  children: ReactNode;
  type?: "button" | "submit";
  disabled?: boolean;
  className?: string;
  onClick?: () => void;
};

export default function PrimaryButton({
  href,
  children,
  type = "button",
  disabled = false,
  className = "",
  onClick,
}: PrimaryButtonProps) {
  const styles = `
    ev-primary-button
    min-h-11
    px-5
    py-2.5
    text-sm
    font-medium
    ${disabled ? "cursor-not-allowed opacity-50" : ""}
    ${className}
  `;

  if (href) {
    return (
      <Link href={href} className={styles}>
        {children}
      </Link>
    );
  }

  return (
    <button
      type={type}
      disabled={disabled}
      onClick={onClick}
      className={styles}
    >
      {children}
    </button>
  );
}
