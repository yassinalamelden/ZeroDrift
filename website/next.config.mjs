// Static export for GitHub Pages. PAGES_BASE_PATH is set by the deploy workflow ("/ZeroDrift"); locally it is empty.
const base = process.env.PAGES_BASE_PATH || "";

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export",
  basePath: base,
  trailingSlash: true,
  images: { unoptimized: true },
  env: { NEXT_PUBLIC_BASE_PATH: base },
  reactStrictMode: true,
};

export default nextConfig;
