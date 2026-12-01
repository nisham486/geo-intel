/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        display: ["Space Grotesk", "Inter", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
      colors: {
        navy: {
          950: "#060913",
          900: "#0a0f1e",
          850: "#0f172a",
          800: "#141d33",
        },
        accent: {
          purple: "#8b5cf6",
          cyan: "#06b6d4",
        },
      },
    },
  },
  plugins: [],
};
