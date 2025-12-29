const fileInput = document.getElementById("file");
const btn = document.getElementById("btn");
const img = document.getElementById("img");
const hintBox = document.getElementById("hintBox");
const statusEl = document.getElementById("status");

const actionEl = document.getElementById("action");
const captionEl = document.getElementById("caption");

function setLoading(isLoading){
  btn.disabled = isLoading;
  btn.textContent = isLoading ? "Predicting…" : "Predict";
}

function resetResult(){
  actionEl.textContent = "—";
  captionEl.textContent = "—";
}

fileInput.addEventListener("change", () => {
  const f = fileInput.files?.[0];
  if (!f) return;

  img.src = URL.createObjectURL(f);
  img.style.display = "block";
  if (hintBox) hintBox.style.display = "none";

  statusEl.textContent = "Ready. Click Predict.";
  resetResult();
});

btn.addEventListener("click", async () => {
  const f = fileInput.files?.[0];
  if (!f) {
    statusEl.textContent = "Please select an image first.";
    return;
  }

  setLoading(true);
  statusEl.textContent = "Uploading & running inference…";
  resetResult();

  const fd = new FormData();
  fd.append("file", f);

  try {
    const res = await fetch("/predict", { method: "POST", body: fd });
    const data = await res.json();

    if (!data.ok) throw new Error(data.error || "Prediction failed");

    const r = data.result || {};
    const action = r.action || "Unknown";
    const caption = r.caption || `A person is ${action.toLowerCase()}.`;

    actionEl.textContent = `Action → ${action}`;
    captionEl.textContent = caption;

    statusEl.textContent = "Done ✅";
  } catch (e) {
    statusEl.textContent = "Error: " + e.message;
  } finally {
    setLoading(false);
  }
});
