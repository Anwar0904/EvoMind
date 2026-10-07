export function notifySessionEnd(reason: "logout" | "expired") {
  if (typeof BroadcastChannel === "undefined") return;
  const channel = new BroadcastChannel("evomind-session");
  channel.postMessage(reason);
  channel.close();
}
