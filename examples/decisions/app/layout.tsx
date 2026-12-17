import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import type { ReactNode } from "react";
import { ThemeProvider } from "@/components/theme-provider";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--playground-sans" });
const mono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--playground-mono",
});

export const metadata: Metadata = {
  title: "Decisions Playground | @browser-ai/decisions",
  description: "Run an on-device decision model with the Vercel AI SDK.",
};

export default function RootLayout({
  children,
}: {
  readonly children: ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${mono.variable}`}
      suppressHydrationWarning
    >
      <body className="min-h-screen antialiased">
        <ThemeProvider>{children}</ThemeProvider>
      </body>
    </html>
  );
}
