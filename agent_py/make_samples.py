#!/usr/bin/env python3
"""Create three small, made-up PDFs in samples/ for trying the agent. Safe to re-run."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

SAMPLES = Path(__file__).resolve().parent / "samples"

DOCS = {
    "Resume_Rahul_Verma.pdf": [
        ["Rahul Verma", "Senior Android Developer", "", "Experience: 9 years",
         "Skills: Kotlin, Jetpack Compose, Coroutines, Hilt", "Built offline-first apps with 1M+ installs."],
        ["Projects", "PDF toolkit app: split, merge and compress on device.",
         "Education: B.Tech, Computer Science."],
    ],
    "Interview_questions_android.pdf": [
        ["Interview questions for an Android developer role", "", "1. Explain the Activity lifecycle.",
         "2. What is a coroutine scope?", "3. How does Compose recomposition work?"],
        ["4. How would you reduce APK size?", "5. Describe dependency injection with Hilt."],
        ["6. What is App Check and why use it?", "7. How do you profile memory leaks?"],
    ],
    "Insurance_policy_sample.pdf": [
        ["Sample Term Insurance Policy", "", "Policy number: SAMPLE-000-123", "Policy holder: (specimen)",
         "Sum assured: 10,00,000", "Premium: 9,500 per year"],
        ["Terms and conditions", "This is a specimen document made for software testing."],
    ],
}


def main():
    SAMPLES.mkdir(exist_ok=True)
    for name, pages in DOCS.items():
        c = canvas.Canvas(str(SAMPLES / name), pagesize=A4)
        for lines in pages:
            y = 780
            for i, line in enumerate(lines):
                c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 16 if i == 0 else 12)
                c.drawString(72, y, line)
                y -= 26
            c.showPage()
        c.save()
        print("wrote", SAMPLES / name)


if __name__ == "__main__":
    main()
