import NextLink from "next/link";
import type { ComponentProps } from "react";

export default function AppLink(props: ComponentProps<typeof NextLink>) {
  // Viewport prefetch would perform an authoritative session lookup for every
  // private navigation link. Verify on navigation without that request fan-out.
  return <NextLink {...props} prefetch={props.prefetch ?? false} />;
}
