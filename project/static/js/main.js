const fileInput = document.getElementById('fileInput');
const uploader = document.getElementById('uploader');
const preview = document.getElementById('preview');
const predictBtn = document.getElementById('predictBtn');
const removeBtn = document.getElementById('removeBtn');

// UI Panels
const resultPanel = document.getElementById('resultPanel');
const placeholderPanel = document.getElementById('placeholderPanel');
const loadingState = document.getElementById('loadingState');
const resultContent = document.getElementById('resultContent');
const dropContent = document.getElementById('dropContent');

// Result Elements
const resultText = document.getElementById('resultText');
const resultConfidence = document.getElementById('resultConfidence');
const confidenceBar = document.getElementById('confidenceBar');
const resultRecs = document.getElementById('resultRecs');

let selectedFile = null;

// Drag & Drop Handlers
;['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
  uploader.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
  e.preventDefault();
  e.stopPropagation();
}

['dragenter', 'dragover'].forEach(eventName => {
  uploader.addEventListener(eventName, highlight, false);
});

['dragleave', 'drop'].forEach(eventName => {
  uploader.addEventListener(eventName, unhighlight, false);
});

function highlight(e) {
  uploader.classList.add('active');
}

function unhighlight(e) {
  uploader.classList.remove('active');
}

uploader.addEventListener('drop', handleDrop, false);
uploader.addEventListener('click', () => fileInput.click()); // Click to browse

fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFile(e.target.files[0]);
  }
});

function handleDrop(e) {
  const dt = e.dataTransfer;
  const files = dt.files;
  if (files.length > 0) {
    handleFile(files[0]);
  }
}

function handleFile(file) {
  if (!file.type.startsWith('image/')) {
    alert('Please upload an image file (JPG, PNG).');
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    preview.src = e.target.result;
    preview.classList.remove('hidden');
    dropContent.classList.add('hidden');
    removeBtn.classList.remove('hidden');

    // Enable predict button
    predictBtn.disabled = false;

    // Reset results view if previously shown
    resetResults();
  }
  reader.readAsDataURL(file);
}

removeBtn.addEventListener('click', (e) => {
  e.stopPropagation(); // prevent triggering upload click
  selectedFile = null;
  fileInput.value = '';
  preview.classList.add('hidden');
  dropContent.classList.remove('hidden');
  removeBtn.classList.add('hidden');
  predictBtn.disabled = true;
  resetResults();
});

function resetResults() {
  resultPanel.classList.add('hidden');
  placeholderPanel.classList.remove('hidden');
  resultContent.classList.add('hidden');
  loadingState.classList.add('hidden');
}

// Prediction Logic
predictBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  // Show loading state
  placeholderPanel.classList.add('hidden');
  resultPanel.classList.remove('hidden');
  loadingState.classList.remove('hidden');
  resultContent.classList.add('hidden');

  // Simulate smoother transition
  await new Promise(r => setTimeout(r, 800));

  const fd = new FormData();
  fd.append('image', selectedFile);

  try {
    const res = await fetch('/predict', { method: 'POST', body: fd });
    let data;
    if (res.ok) {
      data = await res.json();
    } else {
      // try to read body (may be plain text or HTML error page)
      const txt = await res.text();
      throw new Error(txt || 'Prediction failed');
    }

    loadingState.classList.add('hidden');
    resultContent.classList.remove('hidden');

    // Populate Data
    resultText.innerText = data.disease;
    const conf = parseFloat(data.confidence).toFixed(1);
    resultConfidence.innerText = conf + '%';

    // show low confidence warning if flagged
    const lowMsg = document.getElementById('lowConfMsg');
    if (data.low_confidence) {
      lowMsg.classList.remove('hidden');
    } else {
      lowMsg.classList.add('hidden');
    }

    // Animate Bar
    setTimeout(() => {
      confidenceBar.style.width = conf + '%';
    }, 100);

    // show probability breakdown if available
    const probSection = document.getElementById('probabilities');
    const probList = document.getElementById('probList');
    if (data.probs) {
      probList.innerHTML = '';
      Object.entries(data.probs).forEach(([cls, pct]) => {
        const li = document.createElement('li');
        li.textContent = `${cls}: ${pct.toFixed(1)}%`;
        probList.appendChild(li);
      });
      probSection.classList.remove('hidden');
    } else {
      probSection.classList.add('hidden');
    }

    // Populate Recommendations
    resultRecs.innerHTML = '';
    if (data.recommendations && data.recommendations.length > 0) {
      data.recommendations.forEach(rec => {
        const item = document.createElement('div');
        item.className = 'glass-card p-4 flex items-start space-x-3 hover:bg-white/10 transition-colors';
        item.innerHTML = `
                      <i class="fa-solid fa-check-circle text-emerald-400 mt-1"></i>
                      <p class="text-sm text-white/90 leading-relaxed">${rec}</p>
                  `;
        resultRecs.appendChild(item);
      });
    } else {
      resultRecs.innerHTML = '<p class="text-white/50 text-sm">No specific recommendations available.</p>';
    }

  } catch (e) {
    alert('Error: ' + e.message);
    resetResults();
  }
});
