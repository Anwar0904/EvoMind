import AuthForm from "@/components/auth-form";
import { safeReturnTo } from "@/lib/auth-navigation";

export default async function Page({ searchParams }: { searchParams: Promise<Record<string, string | string[] | undefined>> }) {
  const query = await searchParams;
  const next = safeReturnTo(typeof query.next === "string" ? query.next : null);
  const notice = query.reason === "expired" ? "Your session has expired. Sign in again."
    : query.registered === "1" ? "Account created. Sign in to get started." : null;
  return <AuthForm mode="login" next={next} notice={notice} />;
}
