export interface SampleJD {
  label: string;
  tag: string;
  text: string;
}

export const SAMPLE_JDS: SampleJD[] = [
  {
    label: "Python Backend (Hybrid)",
    tag: "location relax",
    text: [
      "Python Backend Engineer (Hybrid)",
      "Location: Bengaluru, India",
      "Requirements:",
      "- 2+ years of experience in Python, SQL, FastAPI, PostgreSQL",
      "Nice to have:",
      "- Docker, Redis, CI/CD",
    ].join("\n"),
  },
  {
    label: "MERN Full-Stack",
    tag: "alias match",
    text: [
      "MERN Stack Developer",
      "Location: Noida, India",
      "Requirements:",
      "- JavaScript, React, Node.js, RESTful APIs",
      "Nice to have:",
      "- MongoDB, TypeScript",
    ].join("\n"),
  },
  {
    label: "Rust / Go Systems",
    tag: "geo relax",
    text: [
      "Systems Engineer",
      "Location: Tokyo, Japan",
      "Requirements:",
      "- 5+ years of experience in Rust and Golang",
    ].join("\n"),
  },
  {
    label: "Elixir / Haskell",
    tag: "negative case",
    text: [
      "Functional Systems Engineer",
      "Location: Osaka, Japan",
      "Requirements:",
      "- 8+ years of experience in Elixir and Haskell",
    ].join("\n"),
  },
];
