import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (rel) => readFileSync(new URL(rel, import.meta.url), "utf8");
const app = [read("../src/App.tsx"), read("../src/pages/DoctorDashboard.tsx"), read("../src/pages/PatientPortal.tsx"), read("../src/components/RiskTrendChart.tsx")].join("");
const card = readFileSync(new URL("../src/components/DiseaseModelCard.tsx", import.meta.url), "utf8");

test("Unknown tier is grey, never green", () => {
  assert.ok(app.includes("#64748b"));
  assert.ok(!/tier === 'Unknown'[^;]*emerald/.test(app));
});

test("no XGBoost/composite probability label", () => {
  assert.ok(!app.includes("XGBoost Prob"));
  assert.ok(app.includes("not a probability"));
});

test("abstention banner renders", () => {
  assert.ok(app.includes("Incomplete panel"));
});

test("trend uses triage_index", () => {
  assert.ok(app.includes('dataKey="triage_index"'));
});

test("calibration/disabled badges render in card", () => {
  assert.ok(card.includes("calibration_status"));
  assert.ok(card.includes("gate_reason"));
  assert.ok(card.includes("activation_policy"));
});
