import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Trading Research Lab",
  description: "Single-User Forex & Gold Institutional Research Terminal",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#2C2E39] text-white antialiased">{children}</body>
    </html>
  );
}
