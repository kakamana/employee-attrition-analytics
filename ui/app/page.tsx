"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type ShapDriver = { feature: string; mean_shap_delta: number };
type SimResult = {
  employees_at_risk_before: number;
  employees_at_risk_after: number;
  expected_change: number;
  mean_risk_before: number;
  mean_risk_after: number;
  threshold: number;
  shap_drivers: ShapDriver[];
  disclaimer: string;
};

export default function Home() {
  const [overtimeCap, setOvertimeCap] = useState(15);
  const [payLift, setPayLift] = useState(5);
  const [trainingFloor, setTrainingFloor] = useState(40);
  const [stabilizeMgr, setStabilizeMgr] = useState(true);
  const [relocate, setRelocate] = useState(0);
  const [result, setResult] = useState<SimResult | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const body = {
      overtime_cap_pct: overtimeCap,
      pay_lift_pct: payLift,
      pay_lift_role_levels: [1, 2],
      training_floor_hrs: trainingFloor,
      manager_stabilize: stabilizeMgr,
      relocate_assist_km: relocate > 0 ? relocate : null,
    };
    const res = await fetch(`${API}/simulate_policy`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setResult(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Attrition Policy What-If</h1>
      <p className="opacity-70 mb-6">
        Pull the levers on the left, see how many employees move out of the
        top-15% risk band on the right.
      </p>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-2xl border p-5">
          <h2 className="text-lg font-semibold mb-4">Policy levers</h2>
          <Slider
            label={`Overtime cap: ${overtimeCap}%`}
            value={overtimeCap}
            min={0}
            max={40}
            step={1}
            onChange={setOvertimeCap}
          />
          <Slider
            label={`Pay lift (lower bands): ${payLift}%`}
            value={payLift}
            min={0}
            max={25}
            step={1}
            onChange={setPayLift}
          />
          <Slider
            label={`Training floor: ${trainingFloor} hrs/yr`}
            value={trainingFloor}
            min={0}
            max={120}
            step={5}
            onChange={setTrainingFloor}
          />
          <Slider
            label={`Relocation assist (commute cap, km): ${relocate}`}
            value={relocate}
            min={0}
            max={70}
            step={5}
            onChange={setRelocate}
          />
          <label className="flex items-center gap-2 mt-2 text-sm">
            <input
              type="checkbox"
              checked={stabilizeMgr}
              onChange={(e) => setStabilizeMgr(e.target.checked)}
            />
            Cap manager-change count to 1
          </label>

          <button
            onClick={run}
            disabled={loading}
            className="mt-5 rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
          >
            {loading ? "Simulating..." : "Run simulation"}
          </button>
        </div>

        <div className="rounded-2xl border p-5">
          <h2 className="text-lg font-semibold mb-4">Outcome</h2>
          {!result && (
            <p className="opacity-60 text-sm">
              Run the simulator to see counterfactual at-risk counts and SHAP
              driver shifts.
            </p>
          )}
          {result && (
            <>
              <div className="grid grid-cols-2 gap-3">
                <Stat label="At-risk before" value={result.employees_at_risk_before.toLocaleString()} />
                <Stat label="At-risk after" value={result.employees_at_risk_after.toLocaleString()} />
                <Stat
                  label="Δ at-risk"
                  value={`${result.expected_change > 0 ? "+" : ""}${result.expected_change.toLocaleString()}`}
                />
                <Stat
                  label="Mean risk before / after"
                  value={`${(result.mean_risk_before * 100).toFixed(1)}% → ${(result.mean_risk_after * 100).toFixed(1)}%`}
                />
              </div>
              <div className="mt-5">
                <div className="text-xs uppercase opacity-60">SHAP driver shifts</div>
                <ul className="mt-2 text-sm space-y-1">
                  {result.shap_drivers.map((d, i) => (
                    <li key={i} className="flex justify-between">
                      <span>{d.feature}</span>
                      <span className={d.mean_shap_delta < 0 ? "text-green-700" : "text-red-700"}>
                        {d.mean_shap_delta > 0 ? "+" : ""}
                        {d.mean_shap_delta.toFixed(3)}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
              <p className="mt-5 text-xs opacity-60 italic">
                {result.disclaimer}
              </p>
            </>
          )}
        </div>
      </section>
    </main>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="mb-4">
      <div className="text-sm mb-1">{label}</div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border p-3">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-xl font-semibold mt-1">{value}</div>
    </div>
  );
}
