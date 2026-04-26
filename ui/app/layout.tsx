import "./globals.css";

export const metadata = {
  title: "Employee Attrition Analytics",
  description: "Interpretable ML + policy what-if simulator",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
