/**
 * User Behavior Analytics — Frontend Logic
 *
 * Handles prediction requests, result display, error handling,
 * and UI interactions.
 */

// ─── Configuration ───
const API_BASE = window.location.port
    ? `${window.location.protocol}//${window.location.hostname}:8000`
    : `${window.location.origin}`;

// ─── DOM References ───
const form            = document.getElementById("prediction-form");
const predictBtn      = document.getElementById("predict-btn");
const resultCard      = document.getElementById("result-card");
const errorCard       = document.getElementById("error-card");
const errorMessage    = document.getElementById("error-message");
const gaugeFill       = document.getElementById("gauge-fill");
const gaugeLabel      = document.getElementById("gauge-label");
const resultBadge     = document.getElementById("result-badge");
const resultIcon      = document.getElementById("result-icon");
const resultText      = document.getElementById("result-text");
const detailConf      = document.getElementById("detail-confidence");
const detailProb      = document.getElementById("detail-probability");
const detailClass     = document.getElementById("detail-class");
const statusDot       = document.getElementById("status-dot");
const statusText      = document.getElementById("status-text");

// Gauge arc length (half-circle with r=80): π × 80 ≈ 251.2
const GAUGE_CIRCUMFERENCE = 251.2;

// ─── Inject SVG gradient definition (for gauge) ───
(function injectGaugeGradient() {
    const svg = document.querySelector(".gauge");
    if (!svg) return;
    const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
    defs.innerHTML = `
        <linearGradient id="gauge-gradient" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%"   stop-color="#6366f1"/>
            <stop offset="50%"  stop-color="#8b5cf6"/>
            <stop offset="100%" stop-color="#34d399"/>
        </linearGradient>`;
    svg.prepend(defs);
    // Apply gradient via attribute (CSS url() already set, but ensure it)
    gaugeFill.setAttribute("stroke", "url(#gauge-gradient)");
})();


// ═══════════════════════════════════════════════════════════════
// API Health Check
// ═══════════════════════════════════════════════════════════════

async function checkApiHealth() {
    try {
        const res = await fetch(`${API_BASE}/`, { signal: AbortSignal.timeout(5000) });
        if (res.ok) {
            const data = await res.json();
            statusDot.classList.add("online");
            statusDot.classList.remove("offline");
            statusText.textContent = data.model_loaded ? "Model ready" : "API up · model missing";
        } else {
            throw new Error("API returned non-OK");
        }
    } catch {
        statusDot.classList.add("offline");
        statusDot.classList.remove("online");
        statusText.textContent = "API offline";
    }
}

// Check on load and periodically
checkApiHealth();
setInterval(checkApiHealth, 30_000);


// ═══════════════════════════════════════════════════════════════
// Send Prediction Request
// ═══════════════════════════════════════════════════════════════

/**
 * Collect form data, POST to the /predict endpoint,
 * and hand the response off to displayPrediction().
 */
async function sendPredictionRequest(formData) {
    const payload = {};
    for (const [key, value] of formData.entries()) {
        // Determine if the field should be int or float
        const el = form.elements[key];
        const raw = value.trim();
        if (el && el.step && el.step.includes(".")) {
            payload[key] = parseFloat(raw);
        } else {
            payload[key] = raw.includes(".") ? parseFloat(raw) : parseInt(raw, 10);
        }
    }

    const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });

    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Prediction failed");
    }

    return await res.json();
}


// ═══════════════════════════════════════════════════════════════
// Display Prediction Result
// ═══════════════════════════════════════════════════════════════

/**
 * Animate the gauge and populate the result card.
 * @param {{ prediction: number, probability: number, label: string, confidence: string }} result
 */
function displayPrediction(result) {
    // Show result, hide error
    resultCard.classList.remove("hidden");
    resultCard.classList.add("fade-up");
    errorCard.classList.add("hidden");

    // Gauge animation
    const pct = Math.round(result.probability * 100);
    const offset = GAUGE_CIRCUMFERENCE * (1 - result.probability);
    gaugeFill.style.strokeDashoffset = offset;
    gaugeLabel.textContent = `${pct}%`;

    // Badge
    const purchased = result.prediction === 1;
    resultBadge.className = `result-badge ${purchased ? "purchased" : "not-purchased"}`;
    resultIcon.textContent = purchased ? "✓" : "✗";
    resultText.textContent = result.label;

    // Details
    detailConf.textContent  = result.confidence;
    detailProb.textContent  = `${(result.probability * 100).toFixed(2)}%`;
    detailClass.textContent = result.prediction === 1 ? "1 — Purchased" : "0 — Not Purchased";

    // Scroll into view
    resultCard.scrollIntoView({ behavior: "smooth", block: "center" });
}


// ═══════════════════════════════════════════════════════════════
// Handle Errors
// ═══════════════════════════════════════════════════════════════

/**
 * Show error card with message.
 * @param {Error} error
 */
function handleErrors(error) {
    resultCard.classList.add("hidden");
    errorCard.classList.remove("hidden");
    errorCard.classList.add("fade-up");
    errorMessage.textContent = error.message || "An unexpected error occurred.";
    errorCard.scrollIntoView({ behavior: "smooth", block: "center" });
}


// ═══════════════════════════════════════════════════════════════
// Form Submit Handler
// ═══════════════════════════════════════════════════════════════

form.addEventListener("submit", async (e) => {
    e.preventDefault();

    // Button loading state
    predictBtn.classList.add("loading");
    predictBtn.disabled = true;
    const originalText = predictBtn.innerHTML;
    predictBtn.innerHTML = `<span>Predicting…</span>`;

    try {
        const data = new FormData(form);
        const result = await sendPredictionRequest(data);
        displayPrediction(result);
    } catch (err) {
        handleErrors(err);
    } finally {
        predictBtn.classList.remove("loading");
        predictBtn.disabled = false;
        predictBtn.innerHTML = originalText;
    }
});


