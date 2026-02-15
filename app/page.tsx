import SignLanguageDetector from "@/components/SignLanguageDetector";

export default function Home() {
  return (
    <div className="min-h-screen bg-black text-white flex flex-col items-center justify-center p-4">
      <SignLanguageDetector />
    </div>
  );
}
