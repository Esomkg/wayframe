import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        carbon: {
          950: "#0a0b0c",
          900: "#111214",
          850: "#16181b",
          800: "#1e2024",
          700: "#2b2e33",
        },
        bone: "#e8e3d9",
        stone: "#9d9689",
        amber: {
          400: "#fbbf24",
          500: "#f59e0b",
        },
        phosphor: "#84cc16",
        coral: "#ef4444",
        terracotta: "#d97757",
      },
      fontFamily: {
        mono: ["'JetBrains Mono'", "'IBM Plex Mono'", "ui-monospace", "monospace"],
        sans: ["'Inter'", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
