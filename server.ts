import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: "10mb" }));

// Lazy initializer for Google Gen AI to prevent server crash on startup if key is missing
let aiClient: GoogleGenAI | null = null;
function getGenAI(): GoogleGenAI {
  if (!aiClient) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY environment variable is not set. Please add it in the Secrets panel of AI Studio.");
    }
    aiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiClient;
}

// 1. Analyze API endpoint: Maps Resume vs Job Description, outputs match stats, strengths, and smart questions.
app.post("/api/analyze", async (req, res) => {
  try {
    const { resumeText, jdText } = req.body;
    if (!resumeText || !jdText) {
      return res.status(400).json({ error: "Both resume text and job description text are required." });
    }

    const ai = getGenAI();

    const analysisSchema = {
      type: Type.OBJECT,
      properties: {
        matchScore: {
          type: Type.NUMBER,
          description: "Match score of resume vs JD, from 0 to 100 based on core requirements and qualifications fit.",
        },
        jobTitle: {
          type: Type.STRING,
          description: "The detected target job title from the job description.",
        },
        company: {
          type: Type.STRING,
          description: "The detected target company name from the job description, or a professional placeholder if not found.",
        },
        strengths: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "3 specific professional elements in the resume that strongly support the JD requirements.",
        },
        gaps: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "3 target areas or missing experiences/skills comparing the resume against the JD.",
        },
        recommendations: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "Actionable concrete career training or resume adjustments to bridge these gaps.",
        },
        questions: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              id: { type: Type.STRING, description: "Unique question id, e.g. 'q_1', 'q_2'" },
              text: { type: Type.STRING, description: "A realistic and highly tailored interview question based on the candidate's resume and target JD requirements." },
              type: { type: Type.STRING, description: "Strictly one of: 'behavioral', 'technical', 'situational'" },
              category: { type: Type.STRING, description: "Focus area of the question (e.g., 'API Systems Design', 'Leadership Conflict Resolution')" },
              tips: { type: Type.STRING, description: "Expert coaches' tip detailing what recruiters look for and how the candidate should formulate their STAR structure." },
            },
            required: ["id", "text", "type", "category", "tips"],
          },
          description: "Exactly 6 customized interview questions (2 behavioral, 2 technical, 2 situational) generated specifically to explore mapping gaps.",
        },
      },
      required: ["matchScore", "jobTitle", "company", "strengths", "gaps", "recommendations", "questions"],
    };

    const prompt = `
      You are an expert Talent Acquisition Lead and elite AI Interview Coach.
      Your task is to analyze the candidate's Resume against the Target Job Description (JD).
      
      Perform three actions:
      1. Calculate a rigorous matchScore (0 to 100) based on alignment of qualifications, experience and technical stacks.
      2. Identify specific core strengths, key experience gaps, and bulleted recommendations.
      3. Design exactly 6 high-stakes interview questions customized to probe the candidate's exact experience level against the JD requirements (2 behavioral, 2 technical, and 2 situational).

      RESUME:
      """
      ${resumeText}
      """

      JOB DESCRIPTION (JD):
      """
      ${jdText}
      """
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: analysisSchema,
        systemInstruction: "You are an objective, elite executive recruiter conducting an assessment. Ensure your tone is highly professional and the analysis is thorough.",
      },
    });

    const resultText = response.text;
    if (!resultText) {
      throw new Error("No response text received from Gemini.");
    }

    const data = JSON.parse(resultText);
    res.json(data);
  } catch (error: any) {
    console.error("Analysis API Error:", error);
    res.status(500).json({ error: error.message || "An unexpected error occurred during analysis." });
  }
});

// 2. Feedback API endpoint: Evaluates a candidate's answer to a custom question.
app.post("/api/feedback", async (req, res) => {
  try {
    const { questionText, userAnswer, resumeText, jdText } = req.body;
    if (!questionText || !userAnswer) {
      return res.status(400).json({ error: "Question text and user answer are required." });
    }

    const ai = getGenAI();

    const feedbackSchema = {
      type: Type.OBJECT,
      properties: {
        score: {
          type: Type.NUMBER,
          description: "Performance score for this answer from 0 to 100 based on STAR structure, concrete data, and JD alignment.",
        },
        strengths: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "2 positive aspects of their answer (such as clear communication, proper tech stack mention, etc.).",
        },
        improvements: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "2 actionable corrections with detailed insights on how they could have framed it better (e.g. lacking metrics, missed opportunity to cite a challenge).",
        },
        sampleAnswer: {
          type: Type.STRING,
          description: "A tailored, high-scoring and illustrative version of this answer, showing exactly how they should have answered using their resume facts and STAR guidelines.",
        },
      },
      required: ["score", "strengths", "improvements", "sampleAnswer"],
    };

    const prompt = `
      Evaluate the candidate's interview answer to a specialized question. Provide constructive, hard-hitting, expert feedback.
      
      QUESTION:
      "${questionText}"

      CANDIDATE'S ANSWER:
      "${userAnswer}"

      CANDIDATE'S RESUME CONTEXT (Reference to customize the exemplary response):
      """
      ${resumeText || "Not provided"}
      """

      TARGET JOB DESCRIPTION CONTEXT:
      """
      ${jdText || "Not provided"}
      """
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: feedbackSchema,
        systemInstruction: "You are a professional hiring manager giving high-fidelity direct verbal coaching inside a mock interview simulator. Avoid fluff, be specific, and provide a world-class high-scoring model answer.",
      },
    });

    const resultText = response.text;
    if (!resultText) {
      throw new Error("No feedback response received from Gemini.");
    }

    res.json(JSON.parse(resultText));
  } catch (error: any) {
    console.error("Feedback API Error:", error);
    res.status(500).json({ error: error.message || "An unexpected error occurred during feedback generation." });
  }
});

// 3. Performance Summary API endpoint: Synthesizes individual answered questions into a metric-driven dashboard report.
app.post("/api/performance-report", async (req, res) => {
  try {
    const { answers, resumeText, jdText } = req.body;
    if (!answers || !Array.isArray(answers) || answers.length === 0) {
      return res.status(400).json({ error: "A list of answered questions is required." });
    }

    const ai = getGenAI();

    const performanceSchema = {
      type: Type.OBJECT,
      properties: {
        overallScore: {
          type: Type.NUMBER,
          description: "Aggregated interview performance score from 0 to 100.",
        },
        rubrics: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              name: { type: Type.STRING, description: "Category, e.g. Technical Mastery, Communication Clarity, Solution Architecture, Behavioral Alignment, leadership" },
              score: { type: Type.NUMBER, description: "Score from 0 to 100 for this rubric" },
            },
            required: ["name", "score"],
          },
          description: "Exactly 4 high-trust professional evaluation rubrics assessing their readiness.",
        },
        summary: {
          type: Type.STRING,
          description: "A constructive, executive-level summary showing where they stand e.g., 'Ready with adjustments' or 'Requires practice on technical metrics'.",
        },
        actionItems: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "3 strategic high-yield action steps to execute before the real interview.",
        },
      },
      required: ["overallScore", "rubrics", "summary", "actionItems"],
    };

    const prompt = `
      Please compute a comprehensive final evaluation report for the candidate's interview mock session. Iterate through each answered question and response, calculating metrics.

      SESSION ANSWERS HISTORY:
      ${JSON.stringify(answers, null, 2)}

      RESUME:
      """
      ${resumeText || "Not provided"}
      """

      JOB DESCRIPTION (JD):
      """
      ${jdText || "Not provided"}
      """
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: performanceSchema,
        systemInstruction: "You are the Head of talent and assessment. Synthesize performance across multiple questions and output a quantitative dashboard structure.",
      },
    });

    const resultText = response.text;
    if (!resultText) {
      throw new Error("No performance report response received from Gemini.");
    }

    res.json(JSON.parse(resultText));
  } catch (error: any) {
    console.error("Performance Summary API Error:", error);
    res.status(500).json({ error: error.message || "An unexpected error occurred during synthesis." });
  }
});

// Configure Vite middleware or static files serving
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    console.log("Starting server in Development Mode with Vite live compilation...");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    console.log("Starting server in Production Mode serving static build asset buffers...");
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`InterviewIQ Express Full-Stack server is operational on http://localhost:${PORT}`);
  });
}

startServer();
