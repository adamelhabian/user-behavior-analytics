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

// ═══════════════════════════════════════════════════════════════
// Interactive Sigmoid Canvas
// ═══════════════════════════════════════════════════════════════

const canvas = document.getElementById("sigmoidCanvas");
if (canvas) {
    const ctx = canvas.getContext("2d");
    const slider = document.getElementById("zSlider");
    const zValueSpan = document.getElementById("zValue");
    const pValueStrong = document.getElementById("pValue");

    function sigmoid(z) {
        return 1 / (1 + Math.exp(-z));
    }

    function drawSigmoid(currentZ) {
        const width = canvas.width;
        const height = canvas.height;
        ctx.clearRect(0, 0, width, height);

        const padding = 40;
        const drawWidth = width - padding * 2;
        const drawHeight = height - padding * 2;
        
        // Define ranges
        const minZ = -6;
        const maxZ = 6;
        
        function getX(z) {
            return padding + ((z - minZ) / (maxZ - minZ)) * drawWidth;
        }
        function getY(p) {
            return padding + drawHeight - (p * drawHeight);
        }

        // Draw Grid and Axes
        ctx.strokeStyle = "rgba(255,255,255,0.1)";
        ctx.lineWidth = 1;
        
        // X-axis (y=0 in sigmoid)
        ctx.beginPath();
        ctx.moveTo(padding, getY(0));
        ctx.lineTo(padding + drawWidth, getY(0));
        ctx.stroke();

        // Y-axis (z=0)
        ctx.beginPath();
        ctx.moveTo(getX(0), padding);
        ctx.lineTo(getX(0), padding + drawHeight);
        ctx.stroke();
        
        // y=1 line
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(padding, getY(1));
        ctx.lineTo(padding + drawWidth, getY(1));
        ctx.stroke();
        ctx.setLineDash([]);

        // Draw Labels
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Inter";
        ctx.fillText("Probability = 1", padding - 10, getY(1) - 10);
        ctx.fillText("Probability = 0", padding - 10, getY(0) + 20);
        ctx.fillText("z = 0", getX(0) + 10, padding + drawHeight + 20);

        // Draw Sigmoid Curve
        ctx.beginPath();
        for (let z = minZ; z <= maxZ; z += 0.1) {
            const x = getX(z);
            const y = getY(sigmoid(z));
            if (z === minZ) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = "#8b5cf6"; // accent-2
        ctx.lineWidth = 4;
        ctx.stroke();

        // Draw current point
        const p = sigmoid(currentZ);
        const pointX = getX(currentZ);
        const pointY = getY(p);

        // Guide lines for point
        ctx.strokeStyle = "rgba(52,211,153,0.5)";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(pointX, getY(0));
        ctx.lineTo(pointX, pointY);
        ctx.lineTo(padding, pointY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Dot
        ctx.beginPath();
        ctx.arc(pointX, pointY, 8, 0, Math.PI * 2);
        ctx.fillStyle = "#34d399"; // accent-green
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.stroke();
        
        // Update text
        zValueSpan.textContent = currentZ.toFixed(1);
        pValueStrong.textContent = (p * 100).toFixed(1) + "%";
    }

    slider.addEventListener("input", (e) => {
        drawSigmoid(parseFloat(e.target.value));
    });

    // Initial draw
    drawSigmoid(0);
}
