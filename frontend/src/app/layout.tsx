import React from "react";

export const metadata = {
  title: "JewelFit — 3D Virtual Ear & Jewelry Try-On Studio",
  description: "Local-first 3D head/ear reconstruction and PBR jewelry try-on",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, fontFamily: "system-ui, sans-serif", background: "#0b0d11", color: "#f1f5f9" }}>
        {children}
      </body>
    </html>
  );
}
