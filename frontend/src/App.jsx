import { useEffect, useState } from "react";
import Login from "./Login";
import ResearchEvaluationPage from "./ResearchEvaluation";

import {

  Activity,

  BarChart3,

  Bell,

  ChevronRight,

  ClipboardList,

  FileHeart,

  FileSearch,

  HeartPulse,

  History,

  Home,

  Info,

  LogOut,

  Menu,

  ScanLine,

  Settings,

  ShieldCheck,

  Stethoscope,

  User,

  Users,

  X,

} from "lucide-react";

import "./App.css";

import {

  predictXray,

  uploadXray,

  generateGradCAM,

  createPatient,

  getCurrentUser,
  getPatients,

  getXrays,

  API_BASE_URL,

} from "./api";

function App() {

  const [isAuthenticated, setIsAuthenticated] = useState(
    Boolean(localStorage.getItem("radi_triage_token"))
  );
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [currentUser, setCurrentUser] = useState(() => {
    try {
      const savedUser = localStorage.getItem("radi_triage_user");
      return savedUser ? JSON.parse(savedUser) : null;
    } catch {
      return null;
    }
  });

  const [activePage, setActivePage] = useState("Home");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  useEffect(() => {
    async function verifyAuthentication() {
      const token = localStorage.getItem("radi_triage_token");

      if (!token) {
        setIsAuthenticated(false);
        setCheckingAuth(false);
        return;
      }

      try {
        const user = await getCurrentUser();
        setCurrentUser(user);
        localStorage.setItem("radi_triage_user", JSON.stringify(user));
        setIsAuthenticated(true);
      } catch (error) {
        console.warn("Authentication check failed. Please sign in again.", error);
        localStorage.removeItem("radi_triage_token");
        localStorage.removeItem("radi_triage_user");
        setCurrentUser(null);
        setIsAuthenticated(false);
      } finally {
        setCheckingAuth(false);
      }
    }

    verifyAuthentication();
  }, []);

  function handleLogin(user) {
    setCurrentUser(user);
    setIsAuthenticated(true);
    setActivePage("Home");
  }

  function handleLogout() {
    localStorage.removeItem("radi_triage_token");
    localStorage.removeItem("radi_triage_user");
    setCurrentUser(null);
    setIsAuthenticated(false);
    setActivePage("Home");
  }

  if (checkingAuth) {
    return (
      <div className="login-page">
        <div className="login-card">
          <div className="login-logo">
            <div className="login-logo-icon"><Activity size={30} /></div>
            <div><h1>RadiTriageAI</h1><p>Radiology Intelligence</p></div>
          </div>
          <div className="login-heading">
            <h2>Checking Session</h2>
            <p>Please wait while we verify your secure session.</p>
          </div>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Login onLogin={handleLogin} />;
  }

  const navigationItems = [

    {

      label: "Home",

      icon: Home,

    },

    {

      label: "Dashboard",

      icon: BarChart3,

    },

    {

      label: "New Scan",

      icon: ScanLine,

    },

    { label: "Research Evaluation", icon: BarChart3 },
    {

      label: "Case History",

      icon: History,

    },

  ];

  const accountItems = [

    {

      label: "Profile",

      icon: User,

    },

    {

      label: "About",

      icon: Info,

    },

  ];

  const renderPage = () => {

    switch (activePage) {

      case "Dashboard":

        return <DashboardPage onNavigate={setActivePage} />;

      case "New Scan":

        return <NewScanPage />;

      case "Research Evaluation":
        return <ResearchEvaluationPage />;

      case "Case History":

        return <CaseHistoryPage />;

      case "Profile":

        return <ProfilePage />;

      case "About":

        return <AboutPage />;

      case "Home":

      default:

        return <HomePage onNavigate={setActivePage} />;

    }

  };

  return (

    <div className="app-shell">

      <aside

        className={`sidebar ${

          sidebarOpen ? "sidebar-open" : "sidebar-closed"

        }`}

      >

        <div className="sidebar-top">

          <div className="brand">

            <div className="brand-icon">

              <HeartPulse size={25} strokeWidth={2.2} />

            </div>

            {sidebarOpen && (

              <div className="brand-text">

                <h1>RadiTriageAI</h1>

                <span>Radiology Intelligence</span>

              </div>

            )}

          </div>

          <button

            className="mobile-close-button"

            onClick={() => setSidebarOpen(false)}

          >

            <X size={20} />

          </button>

        </div>

        <div className="sidebar-content">

          <div className="navigation-section">

            {sidebarOpen && (

              <p className="navigation-title">

                MAIN MENU

              </p>

            )}

            {navigationItems.map((item) => {

              const Icon = item.icon;

              const active = activePage === item.label;

              return (

                <button

                  key={item.label}

                  className={`nav-item ${

                    active ? "nav-item-active" : ""

                  }`}

                  onClick={() => setActivePage(item.label)}

                  title={!sidebarOpen ? item.label : ""}

                >

                  <Icon size={20} strokeWidth={2} />

                  {sidebarOpen && (

                    <span>{item.label}</span>

                  )}

                  {sidebarOpen && active && (

                    <ChevronRight

                      className="nav-active-arrow"

                      size={17}

                    />

                  )}

                </button>

              );

            })}

          </div>

          <div className="navigation-section account-navigation">

            {sidebarOpen && (

              <p className="navigation-title">

                ACCOUNT

              </p>

            )}

            {accountItems.map((item) => {

              const Icon = item.icon;

              const active = activePage === item.label;

              return (

                <button

                  key={item.label}

                  className={`nav-item ${

                    active ? "nav-item-active" : ""

                  }`}

                  onClick={() => setActivePage(item.label)}

                  title={!sidebarOpen ? item.label : ""}

                >

                  <Icon size={20} strokeWidth={2} />

                  {sidebarOpen && (

                    <span>{item.label}</span>

                  )}

                </button>

              );

            })}

          </div>

        </div>

        <div className="sidebar-bottom">

          <div className="system-status">

            <div className="status-dot"></div>

            {sidebarOpen && (

              <div>

                <strong>System Online</strong>

                <span>AI services operational</span>

              </div>

            )}

          </div>

          <button

            className="logout-button"

            title={!sidebarOpen ? "Logout" : ""}

            onClick={handleLogout}

          >

            <LogOut size={19} />

            {sidebarOpen && <span>Logout</span>}

          </button>

        </div>

      </aside>

      <main

        className={`main-content ${

          sidebarOpen ? "main-with-sidebar" : "main-full"

        }`}

      >

        <header className="topbar">

          <div className="topbar-left">

            <button

              className="sidebar-toggle"

              onClick={() => setSidebarOpen(!sidebarOpen)}

              title="Toggle sidebar"

            >

              <Menu size={21} />

            </button>

            <div className="page-breadcrumb">

              <span>RadiTriageAI</span>

              <ChevronRight size={15} />

              <strong>{activePage}</strong>

            </div>

          </div>

          <div className="topbar-right">

            <button className="notification-button">

              <Bell size={20} />

              <span className="notification-dot"></span>

            </button>

            <div className="doctor-mini-profile">

              <div className="doctor-avatar">

                <Stethoscope size={19} />

              </div>

              <div className="doctor-mini-info">

                <strong>
                  {currentUser?.full_name || currentUser?.name || "Dr. Joshi"}
                </strong>

                <span>Radiologist</span>

              </div>

            </div>

          </div>

        </header>

        <section className="page-container">

          {renderPage()}

        </section>

      </main>

    </div>

  );

}

/* =========================================================

   HOME PAGE

\\========================================================= */

function HomePage({ onNavigate }) {

  return (

    <div className="page">

      <div className="page-heading home-heading">

        <div>

          <div className="heading-label">

            <Activity size={17} />

            Radiology Intelligence Platform

          </div>

          <h2>

            Good day, <span>Dr. Joshi</span>

          </h2>

          <p>

            Welcome back. Review your radiology workflow

            and analyze new chest X-ray studies.

          </p>

        </div>

        <div className="online-badge">

          <span></span>

          System Online

        </div>

      </div>

      <div className="hero-card">

        <div className="hero-content">

          <div className="hero-icon">

            <ScanLine size={28} />

          </div>

          <div>

            <h3>AI-Powered Chest X-ray Analysis</h3>

            <p>

              Upload a chest X-ray and use our AI-assisted

              analysis workflow to review model predictions,

              confidence scores and explainability heatmaps.

            </p>

          </div>

        </div>

        <button

          className="primary-button"

          onClick={() => onNavigate("New Scan")}

        >

          <ScanLine size={19} />

          Start New Scan

          <ChevronRight size={18} />

        </button>

      </div>

      <div className="section-heading">

        <div>

          <h3>Overview</h3>

          <p>Your radiology activity at a glance.</p>

        </div>

      </div>

      <div className="stats-grid">

        <StatCard

          icon={<ClipboardList size={22} />}

          title="Total Cases"

          value="128"

          subtitle="+12 this month"

          type="cyan"

        />

        <StatCard

          icon={<ShieldCheck size={22} />}

          title="Critical Cases"

          value="18"

          subtitle="Requires review"

          type="red"

        />

        <StatCard

          icon={<Activity size={22} />}

          title="Average Risk Score"

          value="42.8"

          subtitle="Across analyzed cases"

          type="purple"

        />

        <StatCard

          icon={<BarChart3 size={22} />}

          title="This Month"

          value="34"

          subtitle="Cases analyzed"

          type="green"

        />

      </div>

      <div className="quick-actions-grid">

        <QuickAction

          icon={<FileSearch size={23} />}

          title="Analyze Scan"

          description="Upload and analyze a new chest X-ray."

          buttonText="Start Analysis"

          onClick={() => onNavigate("New Scan")}

          type="cyan"

        />

        <QuickAction

          icon={<History size={23} />}

          title="Case History"

          description="Review previously analyzed patient cases."

          buttonText="View Cases"

          onClick={() => onNavigate("Case History")}

          type="purple"

        />

        <QuickAction

          icon={<BarChart3 size={23} />}

          title="Analytics"

          description="View trends and case statistics."

          buttonText="Open Dashboard"

          onClick={() => onNavigate("Dashboard")}

          type="green"

        />

      </div>

      <div className="home-bottom-grid">

        <div className="info-card">

          <div className="card-heading">

            <div className="heading-icon cyan-icon">

              <HeartPulse size={20} />

            </div>

            <div>

              <h3>AI-Assisted Workflow</h3>

              <p>Designed for radiology decision support.</p>

            </div>

          </div>

          <div className="workflow-list">

            <WorkflowItem

              number="01"

              title="Upload"

              description="Upload a chest X-ray study."

            />

            <WorkflowItem

              number="02"

              title="Analyze"

              description="Run the AI prediction pipeline."

            />

            <WorkflowItem

              number="03"

              title="Explain"

              description="Review the Grad-CAM heatmap."

            />

            <WorkflowItem

              number="04"

              title="Review"

              description="Review results and patient information."

            />

          </div>

        </div>

        <div className="doctor-card">

          <div className="doctor-card-top">

            <div className="large-doctor-avatar">

              <Stethoscope size={30} />

            </div>

            <div>

              <span className="doctor-label">

                CURRENT USER

              </span>

              <h3>Dr. Joshi</h3>

              <p>Radiologist</p>

            </div>

          </div>

          <div className="doctor-details">

            <div>

              <span>Hospital / Clinic</span>

              <strong>Radiology Department</strong>

            </div>

            <div>

              <span>License</span>

              <strong>••••••••••</strong>

            </div>

          </div>

          <div className="secure-badge">

            <ShieldCheck size={16} />

            Secure clinical workspace

          </div>

        </div>

      </div>

      <Disclaimer />

    </div>

  );

}

/* =========================================================

   DASHBOARD PAGE

\\========================================================= */

function DashboardPage({ onNavigate }) {

  const [xrays, setXrays] = useState([]);

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState("");

  useEffect(() => {

    let mounted = true;

    async function loadDashboardData() {

      try {

        setLoading(true);

        setError("");

        const data = await getXrays();

        if (mounted) setXrays(Array.isArray(data) ? data : []);

      } catch (err) {

        console.error("Dashboard data loading failed:", err);

        if (mounted) setError("Unable to load dashboard data.");

      } finally {

        if (mounted) setLoading(false);

      }

    }

    loadDashboardData();

    return () => { mounted = false; };

  }, []);

  const totalCases = xrays.length;

  const analyzedCases = xrays.filter(

    (item) => item.processing_status === "analyzed" || item.predicted_label || item.predicted_probability

  );

  const criticalCases = analyzedCases.filter(

    (item) => String(item.triage_level || "").toLowerCase() === "critical"

  ).length;

  const riskScores = analyzedCases.map((item) => Number(item.predicted_probability)).filter(Number.isFinite);

  const averageRiskScore = riskScores.length

    ? riskScores.reduce((sum, value) => sum + value, 0) / riskScores.length

    : 0;

  const now = new Date();

  const thisMonthCases = xrays.filter((item) => {

    if (!item.uploaded_at) return false;

    const date = new Date(item.uploaded_at);

    return date.getMonth() === now.getMonth() && date.getFullYear() === now.getFullYear();

  }).length;

  const lastMonthDate = new Date(now.getFullYear(), now.getMonth() - 1, 1);

  const lastMonthCases = xrays.filter((item) => {

    if (!item.uploaded_at) return false;

    const date = new Date(item.uploaded_at);

    return date.getMonth() === lastMonthDate.getMonth() && date.getFullYear() === lastMonthDate.getFullYear();

  }).length;

  const monthDifference = lastMonthCases > 0

    ? ((thisMonthCases - lastMonthCases) / lastMonthCases) * 100

    : thisMonthCases > 0 ? 100 : 0;

  const routineCases = analyzedCases.filter((item) => String(item.triage_level || "").toLowerCase() === "routine").length;

  const moderateCases = analyzedCases.filter((item) => String(item.triage_level || "").toLowerCase() === "moderate").length;

  const criticalCasesCount = analyzedCases.filter((item) => String(item.triage_level || "").toLowerCase() === "critical").length;

  const urgencyTotal = routineCases + moderateCases + criticalCasesCount;

  const monthNames = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];

  const monthlyData = [];

  for (let i = 5; i >= 0; i--) {

    const date = new Date(now.getFullYear(), now.getMonth() - i, 1);

    const year = date.getFullYear();

    const month = date.getMonth();

    const monthCases = xrays.filter((item) => {

      if (!item.uploaded_at) return false;

      const itemDate = new Date(item.uploaded_at);

      return itemDate.getFullYear() === year && itemDate.getMonth() === month;

    });

    const scores = monthCases.map((item) => Number(item.predicted_probability)).filter(Number.isFinite);

    monthlyData.push({

      month: monthNames[month],

      year,

      cases: monthCases.length,

      risk: scores.length ? Number((scores.reduce((sum, value) => sum + value, 0) / scores.length).toFixed(1)) : 0,

    });

  }

  const maxMonthlyCases = Math.max(...monthlyData.map((item) => item.cases), 1);

  const routineDegrees = urgencyTotal ? (routineCases / urgencyTotal) * 360 : 0;

  const moderateDegrees = urgencyTotal ? (moderateCases / urgencyTotal) * 360 : 0;

  const donutBackground = urgencyTotal

    ? `conic-gradient(#22c55e 0deg ${routineDegrees}deg, #eab308 ${routineDegrees}deg ${routineDegrees + moderateDegrees}deg, #ef4444 ${routineDegrees + moderateDegrees}deg 360deg)`

    : "conic-gradient(#263241 0deg 360deg)";

  const riskPoints = monthlyData.map((item, index) => ({

    ...item,

    x: monthlyData.length === 1 ? 50 : (index / (monthlyData.length - 1)) * 100,

    y: 100 - Math.max(0, Math.min(100, item.risk)),

  }));

  const riskPolyline = riskPoints.map((point) => `${point.x},${point.y}`).join(" ");

  return (

    <div className="page">

      <div className="page-heading">

        <div>

          <div className="heading-label"><BarChart3 size={17} />Analytics</div>

          <h2>Dashboard</h2>

          <p>Monitor your radiology cases and AI-assisted analysis activity.</p>

        </div>

        <button className="primary-button" onClick={() => onNavigate("New Scan")}>

          <ScanLine size={18} />New Scan

        </button>

      </div>

      {loading && <div style={{ marginBottom: "16px", padding: "12px 16px", borderRadius: "10px", background: "rgba(0, 212, 255, 0.08)", border: "1px solid rgba(0, 212, 255, 0.2)" }}>Loading real dashboard data...</div>}

      {error && <div style={{ marginBottom: "16px", padding: "12px 16px", borderRadius: "10px", background: "rgba(239, 68, 68, 0.08)", border: "1px solid rgba(239, 68, 68, 0.25)", color: "#f87171" }}>{error}</div>}

      <div className="stats-grid">

        <StatCard icon={<ClipboardList size={22} />} title="Total Cases" value={loading ? "..." : String(totalCases)} subtitle={loading ? "Loading..." : `+${thisMonthCases} this month`} type="cyan" />

        <StatCard icon={<ShieldCheck size={22} />} title="Critical Cases" value={loading ? "..." : String(criticalCases)} subtitle={analyzedCases.length ? `${((criticalCases / analyzedCases.length) * 100).toFixed(1)}% of analyzed cases` : "0% of analyzed cases"} type="red" />

        <StatCard icon={<Activity size={22} />} title="Average Risk Score" value={loading ? "..." : averageRiskScore.toFixed(1)} subtitle={riskScores.length ? "Current analyzed average" : "No analyzed cases"} type="purple" />

        <StatCard icon={<BarChart3 size={22} />} title="This Month" value={loading ? "..." : String(thisMonthCases)} subtitle={lastMonthCases ? `${monthDifference >= 0 ? "+" : ""}${monthDifference.toFixed(1)}% from last month` : "Compared with last month"} type="green" />

      </div>

      <div className="dashboard-grid">

        <div className="chart-card">

          <div className="chart-card-heading">

            <div><h3>Urgency Distribution</h3><p>Distribution of analyzed cases.</p></div>

            <button className="small-icon-button"><BarChart3 size={17} /></button>

          </div>

          <div className="donut-area">

            <div className="donut-chart" style={{ background: donutBackground }}>

              <div className="donut-center"><strong>{loading ? "..." : urgencyTotal}</strong><span>Cases</span></div>

            </div>

            <div className="chart-legend">

              <LegendItem color="green" label="Low" value={String(routineCases)} />

              <LegendItem color="yellow" label="Medium" value={String(moderateCases)} />

              <LegendItem color="red" label="High" value={String(criticalCasesCount)} />

            </div>

          </div>

        </div>

        <div className="chart-card">

          <div className="chart-card-heading">

            <div><h3>Risk Score Trend</h3><p>Average model score over time.</p></div>

            <span className="chart-period">Last 6 months</span>

          </div>

          <div className="line-chart">

            <div className="chart-y-axis"><span>100</span><span>75</span><span>50</span><span>25</span><span>0</span></div>

            <div className="chart-area">

              <div className="grid-line line-one"></div><div className="grid-line line-two"></div><div className="grid-line line-three"></div><div className="grid-line line-four"></div><div className="grid-line line-five"></div>

              <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", overflow: "visible", pointerEvents: "none" }}>

                <polyline points={riskPolyline} fill="none" stroke="#22d3ee" strokeWidth="2" vectorEffect="non-scaling-stroke" />

                {riskPoints.map((point, index) => <circle key={`${point.month}-${index}`} cx={point.x} cy={point.y} r="1.8" fill="#22d3ee" vectorEffect="non-scaling-stroke" />)}

              </svg>

              <div className="chart-x-axis">{monthlyData.map((item) => <span key={`${item.month}-${item.year}`}>{item.month}</span>)}</div>

            </div>

          </div>

        </div>

      </div>

      <div className="chart-card full-chart">

        <div className="chart-card-heading"><div><h3>Case Volume Breakdown</h3><p>Number of analyzed cases by month.</p></div></div>

        <div className="bar-chart">

          {monthlyData.map((item) => {

            const barHeight = item.cases === 0 ? 4 : Math.max(8, (item.cases / maxMonthlyCases) * 150);

            return <div className="bar-column" key={`${item.month}-${item.year}`}><div className="bar-value">{item.cases}</div><div className="bar" style={{ height: `${barHeight}px` }}></div><span>{item.month}</span></div>;

          })}

        </div>

      </div>

    </div>

  );

}

function NewScanPage() {

  const [formData, setFormData] = useState({

    patientName: "",

    patientId: "",

    age: "",

    gender: "",

    clinicalNotes: "",

  });

  const [selectedFile, setSelectedFile] = useState(null);

  const [previewUrl, setPreviewUrl] = useState("");

  const [uploadedXray, setUploadedXray] = useState(null);

  const [uploading, setUploading] = useState(false);

  const [uploadMessage, setUploadMessage] = useState("");

  const [prediction, setPrediction] = useState(null);

  const [analyzing, setAnalyzing] = useState(false);

  const [analysisMessage, setAnalysisMessage] = useState("");

  const [gradcam, setGradcam] = useState(null);

  const [generatingGradcam, setGeneratingGradcam] = useState(false);

  const [gradcamMessage, setGradcamMessage] = useState("");

  const getUploadedXrayId = () => {

  return (

      uploadedXray?.id ??

      uploadedXray?.xray_id ??

      uploadedXray?.xrayId ??

      uploadedXray?.data?.id ??

      uploadedXray?.data?.xray_id ??

      null

    );

  };

  // Show only the three highest-ranked disease findings.
  // Exclude "No Finding" (not a disease) and "Support Devices" (not a disease).
  // These are raw model scores, not calibrated clinical probabilities.
  const topThreePredictions = Array.isArray(prediction?.predictions)
    ? prediction.predictions
        .filter((item) =>
          item &&
          item.label &&
          item.label !== "No Finding" &&
          item.label !== "Support Devices" &&
          Number.isFinite(Number(item.probability))
        )
        .sort((a, b) => Number(b.probability) - Number(a.probability))
        .slice(0, 3)
    : [];

const handleChange = (field, value) => {

    setFormData((previous) => ({

      ...previous,

      [field]: value,

    }));

  };

  const handleFileChange = (event) => {

    const file = event.target.files?.[0];

    setUploadedXray(null);

    setUploadMessage("");

    setPrediction(null);

    setAnalysisMessage("");

    setGradcam(null);

    setGradcamMessage("");

    if (!file) {

      setSelectedFile(null);

      setPreviewUrl("");

      return;

    }

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {

      alert("Please select a JPG, JPEG, or PNG image.");

      event.target.value = "";

      setSelectedFile(null);

      setPreviewUrl("");

      return;

    }

    if (file.size > 10 * 1024 * 1024) {

      alert("Maximum file size is 10 MB.");

      event.target.value = "";

      setSelectedFile(null);

      setPreviewUrl("");

      return;

    }

    setSelectedFile(file);

    setPreviewUrl(URL.createObjectURL(file));

  };

  const handleUploadXray = async () => {

    if (!selectedFile) {

      alert("Please select an X-ray first.");

      return;

    }

    if (!formData.patientName.trim()) {

      alert("Please enter the patient name.");

      return;

    }

    if (!formData.patientId.trim()) {

      alert("Please enter the patient ID.");

      return;

    }

    setUploading(true);

    setUploadMessage("");

    setPrediction(null);

    setAnalysisMessage("");

    setGradcam(null);

    setGradcamMessage("");

    try {

      const patientAge = Number(formData.age);

      if (!Number.isInteger(patientAge) || patientAge < 0 || patientAge > 120) {

        alert("Please enter a valid patient age between 0 and 120.");

        setUploading(false);

        return;

      }

      const patientIdentifier = formData.patientId.trim();

      const patientName = formData.patientName.trim();

      console.log("Checking patient record...");

      const patients = await getPatients();

      const existingPatient = Array.isArray(patients)

        ? patients.find(

            (patient) =>

              String(patient?.patient_identifier || "").trim().toLowerCase() ===

              patientIdentifier.toLowerCase()

          )

        : null;

      let patient;

      if (existingPatient) {

        console.log("Existing patient found:", existingPatient);

        patient = existingPatient;

      } else {

        console.log("Patient not found. Creating patient record...");

        patient = await createPatient({

          patient_identifier: patientIdentifier,

          full_name: patientName,

          age: patientAge,

          gender: formData.gender,

        });

        console.log("Patient created:", patient);

      }

      const patientDatabaseId = patient?.id;

      if (!patientDatabaseId) {

        throw new Error(

          "Patient record was found/created, but no database patient ID was returned."

        );

      }

      console.log("Uploading X-ray for patient ID:", patientDatabaseId);

      const result = await uploadXray(patientDatabaseId, selectedFile);

      setUploadedXray(result);

      setUploadMessage("Patient saved and X-ray uploaded successfully.");

    } catch (error) {

      console.error("X-ray upload failed:", error);

      setUploadMessage(

        error.message || "X-ray upload failed. Please try again."

      );

    } finally {

      setUploading(false);

    }

  };

  const handleAnalyzeXray = async () => {

    const xrayId = getUploadedXrayId();

    if (!xrayId) {

      alert("Please click Upload X-ray first and wait for the upload to finish.");

      return;

    }

    setAnalyzing(true);

    setAnalysisMessage("");

    setPrediction(null);

    try {

      console.log("Analyzing X-ray ID:", xrayId);

      const result = await predictXray(xrayId);

      console.log("Prediction response:", result);

      setPrediction(result);

      setAnalysisMessage("Updated three-model weighted ensemble analysis completed. Research use only; not for clinical diagnosis.");

      // Automatically generate Grad-CAM for the highest-scoring disease class.
      // No Finding (class index 0) is excluded from disease-class visualization.
      const automaticGradcamCandidates = (result?.predictions || []).filter(
        (item) =>
          item &&
          Number.isInteger(Number(item.class_index)) &&
          Number(item.class_index) >= 1 &&
          Number(item.class_index) <= 13 &&
          item.label !== "Support Devices" &&
          Number.isFinite(Number(item.probability))
      );
      const automaticGradcamClass = automaticGradcamCandidates.reduce((highest, item) => {
        if (!highest || Number(item.probability) > Number(highest.probability)) return item;
        return highest;
      }, null);

      setGradcam(null);
      if (automaticGradcamClass) {
        setGeneratingGradcam(true);
        setGradcamMessage(`Generating experimental Grad-CAM for ${automaticGradcamClass.label}…`);
        try {
          const heatmapResult = await generateGradCAM(
            xrayId,
            Number(automaticGradcamClass.class_index)
          );
          if (heatmapResult?.image_url) {
            setGradcam(heatmapResult);
            setGradcamMessage(`Grad-CAM heatmap generated for ${automaticGradcamClass.label}. Experimental visualization only.`);
          } else {
            setGradcamMessage("Prediction completed, but the Grad-CAM endpoint returned no heatmap image.");
          }
        } catch (heatmapError) {
          console.error("Automatic Grad-CAM generation failed:", heatmapError);
          setGradcamMessage(heatmapError.message || "Prediction completed, but automatic Grad-CAM generation failed.");
        } finally {
          setGeneratingGradcam(false);
        }
      } else {
        setGradcamMessage("Prediction completed, but no eligible disease class was returned for Grad-CAM.");
      }

    } catch (error) {

      console.error("X-ray analysis failed:", error);

      setAnalysisMessage(

        error.message || "X-ray analysis failed. Please try again."

      );

    } finally {

      setAnalyzing(false);

    }

  };

  const handleGenerateGradCAM = async () => {

    const xrayId = getUploadedXrayId();

    if (!xrayId) {
      alert("Please upload and analyze the X-ray first.");
      return;
    }

    if (!prediction) {
      alert("Please run Analyze X-ray first.");
      return;
    }

    // Automatically visualize the highest-scoring disease class, excluding
    // "No Finding" (class index 0). This remains an experimental explanation,
    // not evidence that the model's output is clinically correct.
    const gradcamCandidates = (prediction?.predictions || [])
      .filter((item) =>
        item &&
        Number.isInteger(Number(item.class_index)) &&
        Number(item.class_index) >= 1 &&
        Number(item.class_index) <= 13 &&
        item.label !== "Support Devices" &&
        Number.isFinite(Number(item.probability))
      );

    const selectedPrediction = gradcamCandidates.reduce((highest, item) => {
      if (!highest || Number(item.probability) > Number(highest.probability)) return item;
      return highest;
    }, null);

    if (!selectedPrediction) {
      alert("No eligible disease-class scores were returned for Grad-CAM.");
      return;
    }

    const selectedPredictionIndex = Number(selectedPrediction.class_index);

    setGeneratingGradcam(true);

    setGradcamMessage("");

    setGradcam(null);

    try {

      console.log(

        "Generating Grad-CAM for X-ray ID:",

        xrayId,

        "Class index:",

        selectedPredictionIndex,

        "Label:",

        selectedPrediction.label

      );

      const result = await generateGradCAM(

        xrayId,

        selectedPredictionIndex

      );

      console.log("Grad-CAM response:", result);

      if (result?.image_url) {

        setGradcam(result);

        setGradcamMessage("Grad-CAM generated successfully.");

      } else {

        setGradcam(null);

        setGradcamMessage(

          "Grad-CAM was generated, but no image URL was returned."

        );

      }

    } catch (error) {

      console.error("Grad-CAM generation failed:", error);

      setGradcamMessage(

        error.message || "Grad-CAM generation failed. Please try again."

      );

    } finally {

      setGeneratingGradcam(false);

    }

  };

  return (

    <div className="page">

      <div className="page-heading">

        <div>

          <div className="heading-label">

            <ScanLine size={17} />

            AI Analysis

          </div>

          <h2>New Scan Analysis</h2>

          <p>

            Enter patient information and upload a chest

            X-ray for AI-assisted analysis.

          </p>

        </div>

        <div className="research-badge">

          <ShieldCheck size={16} />

          Research Mode

        </div>

      </div>

      <div className="scan-layout">

        <div className="scan-left-column">

          <div className="form-card">

            <div className="card-title-row">

              <div>

                <h3>Patient Information</h3>

                <p>Enter the patient's basic details.</p>

              </div>

              <Users size={21} />

            </div>

            <div className="form-grid">

              <FormField

                label="Patient Name"

                placeholder="Enter patient name"

                value={formData.patientName}

                onChange={(value) => handleChange("patientName", value)}

              />

              <FormField

                label="Patient ID"

                placeholder="Enter patient ID"

                value={formData.patientId}

                onChange={(value) => handleChange("patientId", value)}

              />

              <FormField

                label="Age"

                placeholder="Enter age"

                type="number"

                value={formData.age}

                onChange={(value) => handleChange("age", value)}

              />

              <div className="form-field">

                <label>Gender</label>

                <select

                  value={formData.gender}

                  onChange={(event) =>

                    handleChange("gender", event.target.value)

                  }

                >

                  <option value="" disabled>

                    Select gender

                  </option>

                  <option>Male</option>

                  <option>Female</option>

                  <option>Other</option>

                </select>

              </div>

            </div>

            <div className="form-field full-field">

              <label>Clinical Notes</label>

              <textarea

                placeholder="Enter relevant clinical notes..."

                rows="4"

                value={formData.clinicalNotes}

                onChange={(event) =>

                  handleChange("clinicalNotes", event.target.value)

                }

              ></textarea>

            </div>

          </div>

          <div className="upload-card">

            <div className="card-title-row">

              <div>

                <h3>Upload Chest X-ray</h3>

                <p>

                  Supported formats: JPG, JPEG, PNG

                </p>

              </div>

              <FileHeart size={21} />

            </div>

            <label className="upload-zone">

              <input

                type="file"

                accept=".jpg,.jpeg,.png"

                onChange={handleFileChange}

              />

              <div className="upload-icon">

                <ScanLine size={31} />

              </div>

              <strong>

                Click to upload an X-ray

              </strong>

              <span>

                or drag and drop your image here

              </span>

              <small>

                Maximum file size: 10 MB

              </small>

            </label>

            <button

              type="button"

              className="primary-button full-button"

              onClick={handleUploadXray}

              disabled={uploading || !selectedFile}

              style={{

                marginTop: "16px",

                opacity: uploading || !selectedFile ? 0.6 : 1,

                cursor:

                  uploading || !selectedFile ? "not-allowed" : "pointer",

              }}

            >

              <FileHeart size={18} />

              {uploading ? "Uploading X-ray..." : "Upload X-ray"}

            </button>

            {uploadMessage && (

              <p

                style={{

                  marginTop: "12px",

                  marginBottom: 0,

                  fontSize: "13px",

                  color: uploadedXray ? "#5eead4" : "#fca5a5",

                }}

              >

                {uploadMessage}

              </p>

            )}

          </div>

        </div>

        <div className="scan-right-column">

          <div className="preview-card">

            <div className="card-title-row">

              <div>

                <h3>Analysis Preview</h3>

                <p>

                  X-ray and AI explainability results.

                </p>

              </div>

              <Activity size={21} />

            </div>

            {previewUrl ? (

              <div className="preview-placeholder">

                <img

                  src={previewUrl}

                  alt="Selected chest X-ray"

                  style={{

                    width: "100%",

                    maxHeight: "320px",

                    objectFit: "contain",

                    borderRadius: "12px",

                  }}

                />

                {gradcam?.image_url && (

                  <div style={{ marginTop: "18px" }}>

                    <h4 style={{ marginBottom: "8px" }}>

                      Weighted Ensemble Grad-CAM Heatmap

                    </h4>

                    <img

                      src={gradcam.image_url}

                      alt="AI Grad-CAM heatmap"

                      style={{

                        width: "100%",

                        maxHeight: "320px",

                        objectFit: "contain",

                        borderRadius: "12px",

                        border: "1px solid rgba(94, 234, 212, 0.25)",

                      }}

                    />

                  </div>

                )}

                <h4>{selectedFile?.name}</h4>

                <p>

                  X-ray selected successfully. AI analysis will be

                  connected in the next step.

                </p>

              </div>

            ) : (

              <div className="preview-placeholder">

                <div className="preview-placeholder-icon">

                  <FileSearch size={35} />

                </div>

                <h4>No X-ray selected</h4>

                <p>

                  Upload a chest X-ray to view the original

                  scan and Grad-CAM heatmap.

                </p>

              </div>

            )}

          </div>

          <div className="result-card">

            <div className="card-title-row">

              <div>

                <h3>AI Prediction</h3>

                <p>Three-Model Weighted Ensemble - research only.</p>

              </div>

              <ShieldCheck size={21} />

            </div>

            <div
              style={{
                marginTop: "16px",
                padding: "16px",
                borderRadius: "12px",
                background: "rgba(34, 211, 238, 0.06)",
                border: "1px solid rgba(34, 211, 238, 0.22)",
              }}
            >
              <div style={{ marginBottom: "14px" }}>
                <strong style={{ fontSize: "15px" }}>Top 3 Predicted Findings</strong>
                <p style={{ margin: "5px 0 0", fontSize: "12px", lineHeight: "1.5", color: "rgba(255,255,255,0.62)" }}>
                  Ranked by the weighted ensemble's uncalibrated output score.
                </p>
              </div>
              {prediction && topThreePredictions.length > 0 ? (
                <div style={{ display: "grid", gap: "12px" }}>
                  {topThreePredictions.map((item, index) => {
                    const score = Number(item.probability) * 100;
                    return (
                      <div
                        key={`${item.label}-${item.class_index ?? index}`}
                        style={{
                          padding: "13px",
                          borderRadius: "10px",
                          background: "rgba(255,255,255,0.035)",
                          border: "1px solid rgba(255,255,255,0.08)",
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px", marginBottom: "8px" }}>
                          <span style={{ fontSize: "14px", fontWeight: 600, color: "#e5fbff" }}>
                            {index + 1}. {item.label}
                          </span>
                          <strong style={{ fontSize: "15px", color: "#67e8f9", whiteSpace: "nowrap" }}>
                            {score.toFixed(2)}%
                          </strong>
                        </div>
                        <div style={{ fontSize: "11px", color: "rgba(255,255,255,0.55)", marginBottom: "7px" }}>
                          Model score (not a confirmed disease probability)
                        </div>
                        <div style={{ height: "7px", borderRadius: "999px", background: "rgba(255,255,255,0.08)", overflow: "hidden" }}>
                          <div style={{ width: `${Math.min(100, Math.max(0, score))}%`, height: "100%", borderRadius: "999px", background: "linear-gradient(90deg, #22d3ee, #5eead4)" }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p style={{ margin: 0, fontSize: "13px", color: "rgba(255,255,255,0.65)" }}>
                  Run an X-ray analysis to display the top three ranked findings.
                </p>
              )}
              <p style={{ margin: "13px 0 0", fontSize: "11px", lineHeight: "1.5", color: "rgba(255,255,255,0.55)" }}>
                Research prototype only. Scores are uncalibrated model outputs and must not be used to diagnose or guide patient care. A qualified clinician must independently review the X-ray.
              </p>
            </div>

            <button

              type="button"

              className="primary-button full-button"

              onClick={handleAnalyzeXray}

              disabled={analyzing || !getUploadedXrayId()}

              style={{

                opacity: analyzing || !getUploadedXrayId() ? 0.6 : 1,

                cursor:

                  analyzing || !getUploadedXrayId()

                    ? "not-allowed"

                    : "pointer",

              }}

            >

              <Activity size={18} />

              {analyzing ? "Analyzing X-ray..." : "Analyze X-ray"}

            </button>

              <p style={{ marginTop: "16px", marginBottom: "8px", fontSize: "12px", lineHeight: "1.5", color: "rgba(255,255,255,0.58)" }}>
                The heatmap is generated automatically for the highest-scoring disease class (excluding “No Finding”).
                This is an experimental visualization and does not confirm a diagnosis.
              </p>

            <button

              type="button"

              className="secondary-button full-button"

              onClick={handleGenerateGradCAM}

              disabled={generatingGradcam || !prediction || !Array.isArray(prediction?.predictions) || prediction.predictions.length === 0}

              style={{

                marginTop: "10px",

                opacity: generatingGradcam || !prediction ? 0.6 : 1,

                cursor:

                  generatingGradcam || !prediction

                    ? "not-allowed"

                    : "pointer",

              }}

            >

              <Activity size={18} />

              {generatingGradcam
                ? "Generating Grad-CAM heatmap..."
                : "Regenerate Grad-CAM heatmap"}

            </button>

            {gradcamMessage && (

              <p

                style={{

                  marginTop: "8px",

                  marginBottom: 0,

                  fontSize: "13px",

                  color: gradcam ? "#5eead4" : "#fca5a5",

                }}

              >

                {gradcamMessage}

              </p>

            )}

            {analysisMessage && (

              <p

                style={{

                  marginTop: "12px",

                  marginBottom: 0,

                  fontSize: "13px",

                  color: prediction ? "#5eead4" : "#fca5a5",

                }}

              >

                {analysisMessage}

              </p>

            )}
            {prediction?.note && (
              <p style={{ marginTop: "12px", marginBottom: 0, fontSize: "11px", lineHeight: "1.5", color: "rgba(255,255,255,0.48)" }}>
                {prediction.note}
              </p>
            )}

          </div>

        </div>

      </div>

      <Disclaimer />

    </div>

  );

}

/* =========================================================

   CASE HISTORY PAGE

\\========================================================= */

function CaseHistoryPage() {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [historyError, setHistoryError] = useState("");
  const [searchTerm, setSearchTerm] = useState("");
  const [severityFilter, setSeverityFilter] = useState("All Severity");
  const [imageUrls, setImageUrls] = useState({});
  const [heatmapUrls, setHeatmapUrls] = useState({});
  const [previewLoading, setPreviewLoading] = useState({});
  const [previewError, setPreviewError] = useState({});

  function getSeverityFromProbability(probability, fallbackTriage = "") {
    // Model scores are experimental, not clinical urgency levels.
    // Keep the existing function signature for callers.
    return "Pending clinician review";
  }

  function getSeverityClass(severity) {
    return String(severity || "low").toLowerCase();
  }

  function parsePredictions(item) {
    if (!item?.prediction_json) return [];

    try {
      const parsed = JSON.parse(item.prediction_json);
      if (!Array.isArray(parsed)) return [];

      return parsed
        .filter((prediction) => prediction && prediction.label)
        .map((prediction, index) => ({
          ...prediction,
          index,
          probability: Number(prediction.probability),
        }))
        .filter((prediction) => Number.isFinite(prediction.probability))
        .sort((a, b) => b.probability - a.probability);
    } catch (error) {
      console.warn("Could not parse prediction_json for X-ray:", item?.id, error);
      return [];
    }
  }

  useEffect(() => {
    let mounted = true;

    async function loadCaseHistory() {
      try {
        setLoading(true);
        setHistoryError("");

        const [xrayResult, patientResult] = await Promise.all([
          getXrays(),
          getPatients(),
        ]);

        const xrays = Array.isArray(xrayResult) ? xrayResult : [];
        const patients = Array.isArray(patientResult) ? patientResult : [];
        const patientMap = new Map(
          patients.map((patient) => [String(patient.id), patient])
        );

        const normalizedCases = xrays.map((item) => {
          const patient = patientMap.get(String(item.patient_id));
          const predictions = parsePredictions(item);
          // Research model scores are not clinically calibrated.
          // Never derive history confidence/risk from a raw score.
          const primaryProbability = NaN;

          const severity = getSeverityFromProbability(
            primaryProbability,
            item.triage_level
          );

          const rawDate =
            item.created_at ||
            item.uploaded_at ||
            item.createdAt ||
            item.uploadedAt;

          let formattedDate = "—";
          if (rawDate) {
            const parsedDate = new Date(rawDate);
            if (!Number.isNaN(parsedDate.getTime())) {
              formattedDate = parsedDate.toLocaleDateString("en-GB", {
                day: "2-digit",
                month: "short",
                year: "numeric",
              });
            }
          }

          // Do not promote the highest raw model score to a primary diagnosis.
          const primaryPrediction =
            item.processing_status === "analyzed"
              ? "No primary diagnosis established"
              : "Not analyzed";

          const confidence = Number.isFinite(primaryProbability)
            ? `${primaryProbability.toFixed(2)}%`
            : "—";

          return {
            ...item,
            xrayId: item.id,
            name:
              patient?.full_name ||
              item.patient_name ||
              item.full_name ||
              `Patient ${item.patient_id}`,
            patientIdentifier:
              patient?.patient_identifier ||
              item.patient_identifier ||
              `Patient-${item.patient_id}`,
            age: patient?.age ?? item.age ?? "—",
            date: formattedDate,
            prediction: primaryPrediction,
            confidence,
            risk: Number.isFinite(primaryProbability)
              ? primaryProbability.toFixed(2)
              : "—",
            severity,
            predictions,
            gradcamClassIndex: (() => {
              const eligible = predictions.find(
                (prediction) =>
                  prediction.label !== "No Finding" &&
                  prediction.label !== "Support Devices"
              );
              const labels = [
                "No Finding",
                "Enlarged Cardiomediastinum",
                "Cardiomegaly",
                "Lung Opacity",
                "Lung Lesion",
                "Edema",
                "Consolidation",
                "Pneumonia",
                "Atelectasis",
                "Pneumothorax",
                "Pleural Effusion",
                "Pleural Other",
                "Fracture",
                "Support Devices",
              ];
              return eligible ? labels.indexOf(eligible.label) : -1;
            })(),
          };
        });

        if (mounted) setCases(normalizedCases);
      } catch (error) {
        console.error("Case history loading failed:", error);
        if (mounted) {
          setHistoryError(
            error.message || "Could not load case history."
          );
        }
      } finally {
        if (mounted) setLoading(false);
      }
    }

    loadCaseHistory();

    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      Object.values(imageUrls).forEach((url) => {
        if (url) URL.revokeObjectURL(url);
      });
      Object.values(heatmapUrls).forEach((url) => {
        if (url) URL.revokeObjectURL(url);
      });
    };
  }, [imageUrls, heatmapUrls]);

  async function loadOriginalImage(xrayId) {
    if (imageUrls[xrayId]) return;

    try {
      setPreviewLoading((previous) => ({ ...previous, [xrayId]: true }));
      setPreviewError((previous) => ({ ...previous, [xrayId]: "" }));

      const token = localStorage.getItem("radi_triage_token");
      const response = await fetch(`${API_BASE_URL}/xrays/${xrayId}/image`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });

      if (!response.ok) {
        throw new Error(`Unable to load X-ray image (${response.status}).`);
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      setImageUrls((previous) => ({ ...previous, [xrayId]: url }));
    } catch (error) {
      console.error("Original X-ray loading failed:", error);
      setPreviewError((previous) => ({
        ...previous,
        [xrayId]: error.message || "Could not load original X-ray.",
      }));
    } finally {
      setPreviewLoading((previous) => ({ ...previous, [xrayId]: false }));
    }
  }

  async function loadGradCAM(item) {
    if (heatmapUrls[item.xrayId]) return;

    if (
      !Number.isInteger(item.gradcamClassIndex) ||
      item.gradcamClassIndex < 1 ||
      item.gradcamClassIndex > 13
    ) {
      setPreviewError((previous) => ({
        ...previous,
        [item.xrayId]: "Grad-CAM is unavailable because no analyzed class was saved.",
      }));
      return;
    }

    try {
      setPreviewLoading((previous) => ({ ...previous, [item.xrayId]: true }));
      setPreviewError((previous) => ({ ...previous, [item.xrayId]: "" }));

      const result = await generateGradCAM(
        item.xrayId,
        item.gradcamClassIndex
      );

      if (!result?.image_url) {
        throw new Error("Grad-CAM image was not returned by the server.");
      }

      setHeatmapUrls((previous) => ({
        ...previous,
        [item.xrayId]: result.image_url,
      }));
    } catch (error) {
      console.error("History Grad-CAM loading failed:", error);
      setPreviewError((previous) => ({
        ...previous,
        [item.xrayId]: error.message || "Could not load Grad-CAM.",
      }));
    } finally {
      setPreviewLoading((previous) => ({ ...previous, [item.xrayId]: false }));
    }
  }

  async function handleViewCase(item) {
    await loadOriginalImage(item.xrayId);

    // Explain the highest-ranked eligible finding only when its class
    // can be mapped to the backend's verified CheXpert label index.
    if (
      Number.isInteger(item.gradcamClassIndex) &&
      item.gradcamClassIndex >= 1 &&
      item.gradcamClassIndex <= 12
    ) {
      await loadGradCAM(item);
    }
  }

  const filteredCases = cases.filter((item) => {
    const search = searchTerm.trim().toLowerCase();

    const matchesSearch =
      !search ||
      String(item.name).toLowerCase().includes(search) ||
      String(item.patientIdentifier).toLowerCase().includes(search) ||
      String(item.prediction).toLowerCase().includes(search);

    const matchesSeverity =
      severityFilter === "All Severity" || item.severity === severityFilter;

    return matchesSearch && matchesSeverity;
  });

  return (
    <div className="page">
      <div className="page-heading">
        <div>
          <div className="heading-label">
            <History size={17} />
            Patient Records
          </div>

          <h2>Case History</h2>

          <p>
            Review previous AI-assisted X-ray analyses and saved triage tags.
          </p>
        </div>
      </div>

      <div className="history-toolbar">
        <div className="search-box">
          <FileSearch size={18} />
          <input
            placeholder="Search patient, case ID or finding..."
            value={searchTerm}
            onChange={(event) => setSearchTerm(event.target.value)}
          />
        </div>

        <select
          value={severityFilter}
          onChange={(event) => setSeverityFilter(event.target.value)}
        >
          <option>All Severity</option>
          <option>Pending clinician review</option>
        </select>
      </div>

      <div className="case-list">
        {loading ? (
          <div className="info-card">
            <p>Loading real case history...</p>
          </div>
        ) : historyError ? (
          <div className="info-card">
            <p style={{ color: "#fca5a5" }}>{historyError}</p>
          </div>
        ) : filteredCases.length === 0 ? (
          <div className="info-card">
            <p>No matching cases found.</p>
          </div>
        ) : (
          filteredCases.map((item) => (
            <div className="case-card" key={`xray-${item.xrayId}`}>
              <div className="case-patient">
                <div className="patient-avatar">
                  <User size={22} />
                </div>

                <div>
                  <h3>{item.name}</h3>
                  <p>
                    {item.patientIdentifier} • Age {item.age}
                  </p>
                  <span>{item.date}</span>
                </div>
              </div>

              <div className="case-scan-preview">
                <div className="fake-xray">
                  {imageUrls[item.xrayId] ? (
                    <img
                      src={imageUrls[item.xrayId]}
                      alt={`Original X-ray for ${item.name}`}
                      style={{
                        width: "100%",
                        height: "100%",
                        objectFit: "cover",
                        borderRadius: "10px",
                      }}
                    />
                  ) : (
                    <>
                      <HeartPulse size={27} />
                      <span>X-ray</span>
                    </>
                  )}
                </div>

                <div className="fake-heatmap">
                  {heatmapUrls[item.xrayId] ? (
                    <img
                      src={heatmapUrls[item.xrayId]}
                      alt={`Grad-CAM for ${item.name}`}
                      style={{
                        width: "100%",
                        height: "100%",
                        objectFit: "cover",
                        borderRadius: "10px",
                      }}
                    />
                  ) : (
                    <>
                      <Activity size={27} />
                      <span>Grad-CAM</span>
                    </>
                  )}
                </div>
              </div>

              <div className="case-result">
                <span className="case-label">Top Model Finding</span>
                <strong>
                  {item.predictions.find(
                    (prediction) =>
                      prediction.label !== "No Finding" &&
                      prediction.label !== "Support Devices"
                  )?.label || "No eligible model finding available"}
                </strong>
                <small style={{ display: "block", marginTop: "5px", color: "#94a3b8" }}>
                  Model-generated finding only — not a confirmed diagnosis.
                </small>

                <div className="confidence-bar">
                  <div
                    style={{
                      width: item.confidence === "—" ? "0%" : item.confidence,
                    }}
                  ></div>
                </div>

                <span className="confidence-text">
                  Model probability {item.confidence}
                </span>

                {(() => {
                  const findings = item.predictions
                    .filter(
                      (prediction) =>
                        prediction.label !== "No Finding" &&
                        prediction.label !== "Support Devices"
                    )
                    .slice(0, 3);

                  return findings.length > 0 ? (
                    <div style={{ marginTop: "8px", fontSize: "12px", color: "#cbd5e1" }}>
                      <strong>Top model findings (raw scores, not clinical probabilities):</strong>
                      <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
                        {findings.map((prediction) => (
                          <li key={prediction.label}>
                            {prediction.label}: {(prediction.probability * 100).toFixed(1)}%
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : (
                    <div style={{ marginTop: "8px", fontSize: "12px", color: "#94a3b8" }}>
                      No eligible disease findings are saved for this case.
                    </div>
                  );
                })()}
                <small style={{ display: "block", marginTop: "6px", color: "#94a3b8" }}>
                  Research prototype only. These scores are uncalibrated and do not establish a diagnosis.
                </small>
              </div>

              <div className="case-risk">
                <span>Risk Score</span>
                <strong>{item.risk}</strong>
                <span
                  className={`urgency-badge ${getSeverityClass(item.severity)}`}
                >
                  {item.severity}
                </span>
                <small style={{ marginTop: "5px", color: "#64748b" }}>
                  Prototype triage tag
                </small>
              </div>

              <div className="case-actions">
                <button
                  className="secondary-button"
                  type="button"
                  onClick={() => handleViewCase(item)}
                  disabled={previewLoading[item.xrayId]}
                >
                  <FileSearch size={17} />
                  {previewLoading[item.xrayId] ? "Loading..." : "View"}
                </button>

                {previewError[item.xrayId] && (
                  <span
                    style={{
                      display: "block",
                      marginTop: "7px",
                      fontSize: "11px",
                      color: "#fca5a5",
                    }}
                  >
                    {previewError[item.xrayId]}
                  </span>
                )}

                <button
                  className="icon-danger-button"
                  type="button"
                  title="Delete is not connected yet"
                  disabled
                  style={{ opacity: 0.5, cursor: "not-allowed" }}
                >
                  <X size={17} />
                </button>
              </div>
            </div>
          ))
        )}
      </div>

      <Disclaimer />
    </div>
  );
}

function ProfilePage() {

  return (

    <div className="page">

      <div className="page-heading">

        <div>

          <div className="heading-label">

            <User size={17} />

            Account

          </div>

          <h2>Profile & Settings</h2>

          <p>

            Manage your professional information and account

            settings.

          </p>

        </div>

      </div>

      <div className="profile-layout">

        <div className="profile-summary-card">

          <div className="profile-large-avatar">

            <Stethoscope size={42} />

          </div>

          <h3>Dr. Joshi</h3>

          <p>Radiologist</p>

          <div className="profile-status">

            <span></span>

            Account Active

          </div>

          <div className="profile-summary-item">

            <ShieldCheck size={18} />

            Secure Workspace

          </div>

          <div className="profile-summary-item">

            <Activity size={18} />

            AI Analysis Enabled

          </div>

        </div>

        <div className="settings-card">

          <div className="card-title-row">

            <div>

              <h3>Professional Information</h3>

              <p>

                Update your professional profile details.

              </p>

            </div>

            <Settings size={21} />

          </div>

          <div className="form-grid">

            <FormField

              label="Full Name"

              placeholder="Dr. Joshi"

              value="Dr. Joshi"

            />

            <FormField

              label="Specialization"

              placeholder="Radiologist"

              value="Radiologist"

            />

            <FormField

              label="Hospital / Clinic"

              placeholder="Radiology Department"

              value="Radiology Department"

            />

            <FormField

              label="Medical License"

              placeholder="Enter license number"

            />

          </div>

          <div className="profile-actions">

            <button className="secondary-button">

              Reset

            </button>

            <button className="primary-button">

              Save Changes

            </button>

          </div>

        </div>

      </div>

    </div>

  );

}

/* =========================================================

   ABOUT PAGE

\\========================================================= */

function AboutPage() {

  return (

    <div className="page">

      <div className="page-heading">

        <div>

          <div className="heading-label">

            <Info size={17} />

            Platform Information

          </div>

          <h2>About RadiTriageAI</h2>

          <p>

            AI-assisted chest X-ray radiology triage research

            platform.

          </p>

        </div>

      </div>

      <div className="about-hero">

        <div className="about-logo">

          <HeartPulse size={38} />

        </div>

        <h3>RadiTriageAI</h3>

        <p>

          AI-powered chest X-ray analysis and radiology

          decision-support research platform.

        </p>

        <span className="version-badge">

          Version 1.0 • Research Prototype

        </span>

      </div>

      <div className="about-grid">

        <AboutCard

          icon={<Activity size={22} />}

          title="AI Analysis"

          text="Uses an ensemble of ResNet50, DenseNet121 and EfficientNet-B0 research models to generate multi-label chest X-ray predictions."

        />

        <AboutCard

          icon={<ScanLine size={22} />}

          title="14 Classes"

          text="The analysis pipeline is configured for the 14 CheXpert thoracic finding classes."

        />

        <AboutCard

          icon={<FileSearch size={22} />}

          title="Explainability"

          text="Grad-CAM visualizations help inspect image regions associated with a model output."

        />

        <AboutCard

          icon={<ShieldCheck size={22} />}

          title="Clinical Safety"

          text="The platform is intended for research and decision support and is not a standalone diagnostic system."

        />

      </div>

      <Disclaimer />

    </div>

  );

}

/* =========================================================

   REUSABLE COMPONENTS

\\========================================================= */

function StatCard({

  icon,

  title,

  value,

  subtitle,

  type,

}) {

  return (

    <div className="stat-card">

      <div className={`stat-icon ${type}-icon`}>

        {icon}

      </div>

      <div className="stat-content">

        <span>{title}</span>

        <strong>{value}</strong>

        <small>{subtitle}</small>

      </div>

    </div>

  );

}

function QuickAction({

  icon,

  title,

  description,

  buttonText,

  onClick,

  type,

}) {

  return (

    <div className="quick-action-card">

      <div className={`quick-action-icon ${type}-icon`}>

        {icon}

      </div>

      <h3>{title}</h3>

      <p>{description}</p>

      <button

        className="text-button"

        onClick={onClick}

      >

        {buttonText}

        <ChevronRight size={17} />

      </button>

    </div>

  );

}

function WorkflowItem({

  number,

  title,

  description,

}) {

  return (

    <div className="workflow-item">

      <div className="workflow-number">

        {number}

      </div>

      <div>

        <strong>{title}</strong>

        <span>{description}</span>

      </div>

    </div>

  );

}

function LegendItem({

  color,

  label,

  value,

}) {

  return (

    <div className="legend-item">

      <span className={`legend-dot ${color}`}></span>

      <span>{label}</span>

      <strong>{value}</strong>

    </div>

  );

}

function FormField({

  label,

  placeholder,

  value = "",

  type = "text",

  onChange,

}) {

  return (

    <div className="form-field">

      <label>{label}</label>

      <input

        type={type}

        placeholder={placeholder}

        value={value}

        onChange={(event) => onChange?.(event.target.value)}

      />

    </div>

  );

}

function AboutCard({

  icon,

  title,

  text,

}) {

  return (

    <div className="about-card">

      <div className="about-card-icon">

        {icon}

      </div>

      <h3>{title}</h3>

      <p>{text}</p>

    </div>

  );

}

function Disclaimer() {

  return (

    <div className="clinical-disclaimer">

      <ShieldCheck size={18} />

      <div>

        <strong>Clinical Decision Support Notice</strong>

        <p>

          RadiTriageAI is a research and development

          prototype. AI-generated predictions and

          Grad-CAM visualizations are not medical diagnoses

          and should not replace review by a qualified

          healthcare professional.

        </p>

      </div>

    </div>

  );

}

export default App;
