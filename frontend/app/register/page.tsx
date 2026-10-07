import AuthForm from "@/components/auth-form";
import { safeReturnTo } from "@/lib/auth-navigation";

export default async function Page({ searchParams }: { searchParams: Promise<Record<string, string | string[] | undefined>> }) {
  const query = await searchParams;
  const next = safeReturnTo(typeof query.next === "string" ? query.next : null);
  const notice = null;
  return <AuthForm mode="register" next={next} notice={notice} />;
}
