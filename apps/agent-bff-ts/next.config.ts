import type { NextConfig } from "next";
import path from "node:path";

const nextConfig: NextConfig = {
  transpilePackages: ["@ecommerce/customer-widget"],
  turbopack: { root: path.resolve(process.cwd(), "..") },
};

export default nextConfig;
