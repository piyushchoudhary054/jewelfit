import React from "react";

export const metadata = {
  title: "JewelFit — 3D Virtual Ear & Jewelry Try-On Studio",
  description: "Local-first 3D head/ear reconstruction and PBR jewelry try-on",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, fontFamily: "system-ui, sans-serif", background: "#F4F1EC", color: "#1b1b1b" }}>
        {children}
      </body>
    </html>
  );
}
