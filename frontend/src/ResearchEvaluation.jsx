import { useMemo, useState } from "react";

const systems = [
  { name: "EfficientNet-B0 V3", auroc: 0.7982820536, ap: 0.8879156206, sensitivity: 0.7474155767, specificity: 0.7481851698, precision: 0.8611978998, f1: 0.7899892106, accuracy: 0.7546476846, note: "Fine-tuned final feature block and classifier" },
  { name: "ResNet50", auroc: 0.7845332203, ap: 0.8759934455, sensitivity: 0.7491239103, specificity: 0.7165598201, precision: 0.8425464454, f1: 0.7844236748, accuracy: 0.7456643511, note: "Frozen backbone; classifier trained" },
  { name: "DenseNet121", auroc: 0.7875325894, ap: 0.8738710247, sensitivity: 0.7537398989, specificity: 0.7115731019, precision: 0.8425552365, f1: 0.7847530959, accuracy: 0.7470730196, note: "Frozen backbone; classifier trained" },
  { name: "Equal-weight ensemble", auroc: 0.8072506130, ap: 0.8894108133, sensitivity: 0.7564818922, specificity: 0.7454466953, precision: 0.8591433912, f1: 0.7951000882, accuracy: 0.7602011360, note: "One-third weight per model" },
  { name: "Validation-optimized ensemble", auroc: 0.8085183551, ap: 0.8905001652, sensitivity: 0.7709727852, specificity: 0.7316652023, precision: 0.8568375381, f1: 0.8033004212, accuracy: 0.7702475926, note: "Weights optimized on validation data; exploratory" },
];

const diseases = [
  { name: "Enlarged Cardiomediastinum", n: 3103, pos: 1070, neg: 2033, threshold: 0.355967, auroc: 0.809065, ap: 0.710679, sens50: 0.508411, spec50: 0.896704, sens: 0.672897, spec: 0.816527 },
  { name: "Cardiomegaly", n: 3566, pos: 2505, neg: 1061, threshold: 0.671974, auroc: 0.872885, ap: 0.935275, sens50: 0.913772, spec50: 0.611687, sens: 0.840319, spec: 0.755891 },
  { name: "Lung Opacity", n: 10781, pos: 10144, neg: 637, threshold: 0.941118, auroc: 0.834756, ap: 0.984857, sens50: 0.996057, spec50: 0.053375, sens: 0.792192, spec: 0.739403 },
  { name: "Lung Lesion", n: 1013, pos: 897, neg: 116, threshold: 0.900256, auroc: 0.724484, ap: 0.951466, sens50: 0.971014, spec50: 0.068966, sens: 0.578595, spec: 0.775862 },
  { name: "Edema", n: 7047, pos: 5065, neg: 1982, threshold: 0.753654, auroc: 0.877517, ap: 0.938249, sens50: 0.941362, spec50: 0.564581, sens: 0.830207, spec: 0.777497 },
  { name: "Consolidation", n: 4080, pos: 1345, neg: 2735, threshold: 0.403226, auroc: 0.897697, ap: 0.845139, sens50: 0.710781, spec50: 0.911152, sens: 0.777695, spec: 0.869835 },
  { name: "Pneumonia", n: 878, pos: 608, neg: 270, threshold: 0.693739, auroc: 0.737415, ap: 0.837557, sens50: 0.888158, spec50: 0.377778, sens: 0.687500, spec: 0.696296 },
  { name: "Atelectasis", n: 3490, pos: 3357, neg: 133, threshold: 0.959808, auroc: 0.747049, ap: 0.983070, sens50: 0.999404, spec50: 0.007519, sens: 0.746202, spec: 0.661654 },
  { name: "Pneumothorax", n: 7306, pos: 1911, neg: 5395, threshold: 0.264646, auroc: 0.771835, ap: 0.541791, sens50: 0.351648, spec50: 0.913253, sens: 0.749346, spec: 0.662651 },
  { name: "Pleural Effusion", n: 11609, pos: 8222, neg: 3387, threshold: 0.716152, auroc: 0.917652, ap: 0.956235, sens50: 0.933471, spec50: 0.699144, sens: 0.865969, spec: 0.828167 },
  { name: "Pleural Other", n: 316, pos: 297, neg: 19, threshold: 0.840427, auroc: 0.661173, ap: 0.954457, sens50: 0.973064, spec50: 0.210526, sens: 0.892256, spec: 0.578947 },
  { name: "Fracture", n: 1182, pos: 896, neg: 286, threshold: 0.857667, auroc: 0.806131, ap: 0.925339, sens50: 0.941964, spec50: 0.241259, sens: 0.645089, spec: 0.849650 },
  { name: "Support Devices", n: 11799, pos: 11250, neg: 549, threshold: 0.956945, auroc: 0.720008, ap: 0.978790, sens50: 0.999911, spec50: 0.001821, sens: 0.638133, spec: 0.714026 },
];

const panel = {
  padding: 20,
  marginBottom: 18,
  borderRadius: 14,
  border: "1px solid var(--border-color, rgba(128,128,128,.25))",
  background: "var(--card-bg, rgba(128,128,128,.06))",
};
const muted = { opacity: 0.76, fontSize: 13, lineHeight: 1.65 };
const th = { padding: "11px 12px", textAlign: "left", borderBottom: "1px solid rgba(128,128,128,.3)", whiteSpace: "nowrap" };
const td = { padding: "10px 12px", borderBottom: "1px solid rgba(128,128,128,.15)", whiteSpace: "nowrap" };
const fmt = (v) => (v * 100).toFixed(2) + "%";
const num = (v) => Number(v).toFixed(4);

function MetricCard({ label, value, detail }) {
  return (
    <div style={{ ...panel, margin: 0, minWidth: 0 }}>
      <div style={muted}>{label}</div>
      <div style={{ fontSize: 27, fontWeight: 750, margin: "8px 0" }}>{value}</div>
      <div style={{ ...muted, fontSize: 12 }}>{detail}</div>
    </div>
  );
}

export default function ResearchEvaluationPage() {
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState("auroc");
  const [thresholdMode, setThresholdMode] = useState("selected");

  const rows = useMemo(() => {
    return diseases
      .filter((d) => d.name.toLowerCase().includes(query.trim().toLowerCase()))
      .sort((a, b) => b[sort] - a[sort]);
  }, [query, sort]);

  const best = systems.find((s) => s.name === "EfficientNet-B0 V3");

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="heading-label">RESEARCH &amp; MODEL VALIDATION</div>
          <h2>Research Evaluation</h2>
          <p>Internal patient-separated CheXpert evaluation · 24 October 2026</p>
        </div>
        <span className="research-badge">Research Only</span>
      </div>

      <section style={{ ...panel, borderColor: "rgba(245,158,11,.55)" }}>
        <strong>Research prototype — not clinically validated</strong>
        <p style={{ ...muted, marginBottom: 0 }}>
          These are retrospective internal evaluation results. The dataset is patient-separated, but the test split was examined in prior experiments; test results are therefore exploratory, not an untouched independent final assessment. This system is not a medical device and must not be used to diagnose, rule out disease, or guide treatment.
        </p>
      </section>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(180px,1fr))", gap: 14, marginBottom: 20 }}>
        <MetricCard label="V3 macro AUROC" value={num(best.auroc)} detail="13 disease labels · validation" />
        <MetricCard label="V3 macro average precision" value={num(best.ap)} detail="Prevalence-sensitive · validation" />
        <MetricCard label="Validation images" value="21,451" detail="6,054 patients" />
        <MetricCard label="Training images" value="172,282" detail="Patient-separated split" />
      </div>

      <section style={panel}>
        <h3>Model comparison</h3>
        <p style={muted}>
          All values below are from the validation comparison. Macro metrics are unweighted means over 13 disease labels; “No Finding” is excluded. AUROC and average precision assess ranking performance. Threshold-dependent metrics use per-disease Youden J thresholds selected and scored on the same validation split.
        </p>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead><tr>{["System", "Macro AUROC", "Macro AP", "Sensitivity*", "Specificity*", "Precision*", "F1*", "Accuracy*"].map((x) => <th key={x} style={th}>{x}</th>)}</tr></thead>
            <tbody>
              {systems.map((s) => (
                <tr key={s.name}>
                  <td style={td}><strong>{s.name}</strong><div style={{ ...muted, fontSize: 11 }}>{s.note}</div></td>
                  <td style={td}>{num(s.auroc)}</td>
                  <td style={td}>{num(s.ap)}</td>
                  <td style={td}>{fmt(s.sensitivity)}</td>
                  <td style={td}>{fmt(s.specificity)}</td>
                  <td style={td}>{fmt(s.precision)}</td>
                  <td style={td}>{fmt(s.f1)}</td>
                  <td style={td}>{fmt(s.accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={muted}>*Per-disease validation-selected thresholds. Threshold selection and scoring on the same split may give optimistic estimates. The optimized ensemble's weights were also selected on validation data; its result is exploratory.</p>
      </section>

      <section style={panel}>
        <h3>Per-disease validation metrics — EfficientNet-B0 V3</h3>
        <p style={muted}>
          AUROC measures ranking discrimination; average precision summarizes precision–recall performance and depends on prevalence. Sensitivity and specificity depend on the chosen threshold. The displayed thresholds are validation-derived for V3 only; they must not be applied to other models.
        </p>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center", margin: "14px 0" }}>
          <label htmlFor="threshold-mode" style={muted}>Operating threshold:</label>
          <select id="threshold-mode" value={thresholdMode} onChange={(e) => setThresholdMode(e.target.value)} style={{ padding: 9, borderRadius: 8 }}>
            <option value="selected">Validation-selected per disease</option>
            <option value="fixed">Fixed 0.50 baseline</option>
          </select>
          <input aria-label="Search disease" placeholder="Search disease..." value={query} onChange={(e) => setQuery(e.target.value)} style={{ padding: 9, borderRadius: 8, minWidth: 160 }} />
          <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort disease results" style={{ padding: 9, borderRadius: 8 }}>
            <option value="auroc">Sort by AUROC</option>
            <option value="ap">Sort by average precision</option>
            <option value="n">Sort by known labels</option>
            <option value="threshold">Sort by threshold</option>
          </select>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead><tr>{["Finding", "Known", "Positive", "Negative", "AUROC", "Average precision", "Threshold", "Sensitivity", "Specificity"].map((x) => <th key={x} style={th}>{x}</th>)}</tr></thead>
            <tbody>
              {rows.map((d) => (
                <tr key={d.name}>
                  <td style={td}>{d.name}</td>
                  <td style={td}>{d.n.toLocaleString("en-US")}</td>
                  <td style={td}>{d.pos.toLocaleString("en-US")}</td>
                  <td style={td}>{d.neg.toLocaleString("en-US")}</td>
                  <td style={td}>{num(d.auroc)}</td>
                  <td style={td}>{num(d.ap)}</td>
                  <td style={td}>{thresholdMode === "fixed" ? "0.5000" : num(d.threshold)}</td>
                  <td style={td}>{fmt(thresholdMode === "fixed" ? d.sens50 : d.sens)}</td>
                  <td style={td}>{fmt(thresholdMode === "fixed" ? d.spec50 : d.spec)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={muted}>Showing {rows.length} of {diseases.length} disease labels. “Known” counts include explicitly labeled positive and negative examples; uncertain or missing labels are excluded. “No Finding” is excluded from disease-level metrics.</p>
      </section>

      <section style={panel}>
        <h3>Experiment protocol</h3>
        <ul style={muted}>
          <li>Dataset: CheXpert; 172,282 training images, 21,451 validation images and 21,135 test images.</li>
          <li>Patient-level and image-path split separation checks passed.</li>
          <li>Architecture: ImageNet-initialized EfficientNet-B0; final feature block and classifier fine-tuned for V3.</li>
          <li>V3 checkpoint: epoch 9; validation masked loss 0.31244.</li>
          <li>Unknown and uncertain labels are masked; “No Finding” is excluded from disease metrics.</li>
          <li>Validation-selected thresholds maximize Youden J per disease. These are model-specific development thresholds, not clinical operating points.</li>
          <li>Ensemble weights were selected by a validation grid search maximizing macro AUROC. Independent confirmation is required.</li>
        </ul>
      </section>

      <section style={panel}>
        <h3>Interpretation and limitations</h3>
        <ul style={muted}>
          <li>These are internal retrospective results on a single dataset; external, prospective and clinical validation have not been performed.</li>
          <li>The ensemble comparison and threshold-dependent results may be optimistic because selection and evaluation occurred on the same validation set.</li>
          <li>Average precision is affected by disease prevalence. Estimates for labels with few positive or negative examples may be unstable.</li>
          <li>Sigmoid outputs are uncalibrated scores, not confirmed disease probabilities.</li>
          <li>Grad-CAM maps are model explanations, not evidence that a finding is present or that the prediction is correct.</li>
          <li>Do not use this prototype for patient triage, diagnosis, treatment decisions, or to replace qualified radiologist review.</li>
        </ul>
      </section>
    </div>
  );
}
