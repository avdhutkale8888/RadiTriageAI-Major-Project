const API_BASE_URL = "http://127.0.0.1:8000";

export async function apiRequest(endpoint, options = {}) {
  const token = localStorage.getItem("radi_triage_token");

  const headers = { ...(options.headers || {}) };

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    const errorText = await response.text();

    throw new Error(
      `API request failed (${response.status}): ${errorText}`
    );
  }

  const contentType = response.headers.get("content-type") || "";

  if (contentType.includes("application/json")) {
    return response.json();
  }

  return response;
}

export async function getCurrentUser() {
  return apiRequest("/auth/me");
}

export async function getPatients() {
  return apiRequest("/patients");
}

export async function createPatient(patientData) {
  return apiRequest("/patients", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      patient_identifier: patientData.patient_identifier,
      full_name: patientData.full_name,
      age: Number(patientData.age),
      gender: patientData.gender,
    }),
  });
}

export async function getXrays() {
  return apiRequest("/xrays");
}

export async function getXray(xrayId) {
  return apiRequest(`/xrays/${xrayId}`);
}

export async function predictXray(xrayId) {
  return apiRequest(`/ensemble/xrays/${xrayId}/predict`, {
    method: "POST",
  });
}

export async function generateGradCAM(xrayId, classIndex) {
  const token = localStorage.getItem("radi_triage_token");

  const formData = new URLSearchParams();

  formData.append("class_index", String(classIndex));

  const headers = {
    "Content-Type": "application/x-www-form-urlencoded",
  };

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(
    `${API_BASE_URL}/experiment5/xrays/${xrayId}/gradcam`,
    {
      method: "POST",
      headers,
      body: formData.toString(),
    }
  );

  if (!response.ok) {
    const errorText = await response.text();

    throw new Error(
      `Grad-CAM request failed (${response.status}): ${errorText}`
    );
  }

  const contentType = response.headers.get("content-type") || "";

  if (!contentType.startsWith("image/")) {
    const responseText = await response.text();

    throw new Error(
      `Grad-CAM endpoint did not return an image. Response: ${responseText}`
    );
  }

  const blob = await response.blob();

  const imageUrl = URL.createObjectURL(blob);

  return {
    image_url: imageUrl,
  };
}

export function getXrayImageUrl(xrayId) {
  return `${API_BASE_URL}/xrays/${xrayId}/image`;
}

export async function uploadXray(patientId, file) {
  const formData = new FormData();

  formData.append("patient_id", String(patientId));
  formData.append("file", file);

  return apiRequest("/xrays/upload", {
    method: "POST",
    body: formData,
  });
}

export { API_BASE_URL };