import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "WAYFRAME // 3D Autonomous Perception & Motion Forecasting Studio",
  description:
    "Waymo-style 3D LiDAR perception, VectorNet/MTR 6-mode motion forecasting, and interactive counterfactual replanning.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-carbon-950 text-bone antialiased">{children}</body>
    </html>
  );
}
