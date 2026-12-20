import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TalentPro — Grounded Resume Matching",
  description:
    "Hybrid dense + sparse resume search over Zilliz Cloud with progressive filter relaxation and verbatim citations.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body
        className="min-h-screen bg-zinc-950 text-zinc-100 antialiased"
        suppressHydrationWarning
      >
        {children}
      </body>
    </html>
  );
}
