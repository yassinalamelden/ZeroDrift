import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import "./globals.css";
import { asset } from "@/lib/format";

// Self-hosted fonts (SIL OFL, licences in app/fonts/): no request leaves the site.
const grotesk = localFont({
  src: [
    { path: "./fonts/space-grotesk-latin-300-normal.woff2", weight: "300" },
    { path: "./fonts/space-grotesk-latin-400-normal.woff2", weight: "400" },
    { path: "./fonts/space-grotesk-latin-500-normal.woff2", weight: "500" },
  ],
  variable: "--font-grotesk", display: "swap",
});
const jetbrains = localFont({
  src: [
    { path: "./fonts/jetbrains-mono-latin-400-normal.woff2", weight: "400" },
    { path: "./fonts/jetbrains-mono-latin-500-normal.woff2", weight: "500" },
    { path: "./fonts/jetbrains-mono-latin-700-normal.woff2", weight: "700" },
  ],
  variable: "--font-jetbrains", display: "swap",
});

export const metadata: Metadata = {
  title: "ZeroDrift: malware drifts, detectors have to keep up",
  description: "ZeroDrift, an E-JUST Deep Learning project: a residual-MLP malware detector on EMBER2024 features, tested against LightGBM and against a year of drift.",
  icons: { icon: asset("/img/favicon.svg") },
};
export const viewport: Viewport = { themeColor: "#0b111c", width: "device-width", initialScale: 1 };

// Applies a saved light theme before the first paint, so the page does not flash dark first.
const themeScript = `try { if (localStorage.getItem("zd-theme") === "light") document.documentElement.dataset.theme = "light"; } catch (e) {}`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${grotesk.variable} ${jetbrains.variable}`} suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: themeScript }} /></head>
      <body>
        <a className="skip" href="#main">Skip to content</a>
        {children}
      </body>
    </html>
  );
}
