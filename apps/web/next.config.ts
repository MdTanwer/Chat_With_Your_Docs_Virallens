import type { NextConfig } from 'next';

// Next.js configuration: output: 'standalone' on Linux/Docker (Windows lacks unprivileged symlinks for standalone trace)
const nextConfig: NextConfig = {
  transpilePackages: ['@repo/shared'],
  experimental: {
    proxyTimeout: 180_000,
  },
  async rewrites() {
    if (process.env.NODE_ENV !== 'development') {
      return [];
    }
    const apiOrigin = process.env.DEV_API_ORIGIN ?? 'http://127.0.0.1:4000';
    return [
      {
        source: '/api/:path*',
        destination: `${apiOrigin}/api/:path*`,
      },
    ];
  },
  webpack: (config) => {
    config.resolve.extensionAlias = {
      ...(config.resolve.extensionAlias ?? {}),
      '.js': ['.ts', '.tsx', '.js'],
    };
    config.resolve.alias = {
      ...(config.resolve.alias ?? {}),
      canvas: false,
    };
    return config;
  },
  ...(process.platform !== 'win32' ? { output: 'standalone' as const } : {}),
};

export default nextConfig;
