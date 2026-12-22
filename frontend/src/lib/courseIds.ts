// Accepts what students type: "ece220, CS 225 math-241".
const COURSE_ID = /\b([A-Za-z]{2,4})[\s-]*(\d{3})\b/g;

export function parseCourseIds(text: string): string[] {
  const ids = [...text.matchAll(COURSE_ID)].map(
    ([, subject, number]) => `${subject.toUpperCase()} ${number}`,
  );
  return [...new Set(ids)];
}
