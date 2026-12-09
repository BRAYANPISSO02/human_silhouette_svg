// ==============================================================================
// Human Silhouette SVG - Frontend Logic (Vanilla JavaScript)
// ==============================================================================

// 1. DOM REFERENCES
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const browseBtn = document.getElementById('browse-btn');

const selectionSection = document.getElementById('selection-section');
const selectionStage = document.getElementById('selection-stage');
const selectionImage = document.getElementById('selection-image');
const maskOverlay = document.getElementById('mask-overlay');
const pointsLayer = document.getElementById('points-layer');
const previewBadge = document.getElementById('preview-badge');
const modeIncludeBtn = document.getElementById('mode-include-btn');
const modeExcludeBtn = document.getElementById('mode-exclude-btn');
const undoPointBtn = document.getElementById('undo-point-btn');
const clearPointsBtn = document.getElementById('clear-points-btn');
const changeImageBtn = document.getElementById('change-image-btn');
const pointsCounter = document.getElementById('points-counter');
const vectorizeAutoBtn = document.getElementById('vectorize-auto-btn');
const vectorizeSelectedBtn = document.getElementById('vectorize-selected-btn');

const loadingState = document.getElementById('loading-state');
const resultsSection = document.getElementById('results-section');
const originalPreview = document.getElementById('original-preview');
const svgContainer = document.getElementById('svg-container');
const downloadBtn = document.getElementById('download-btn');
const adjustSelectionBtn = document.getElementById('adjust-selection-btn');
const resetBtn = document.getElementById('reset-btn');

// 2. APPLICATION STATE
let currentFile = null;
let currentDataUrl = null;
let currentSvgData = null;
let activeLabel = 1; // 1 = include (foreground), 0 = exclude (background)
let selectedPoints = []; // [{ x, y, relX, relY, label }]
let previewRequestId = 0;

// 3. UPLOAD HANDLING (CLICK AND DRAG & DROP)
browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

dropZone.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
        loadSelectedFile(e.target.files[0]);
    }
});

['dragenter', 'dragover'].forEach((eventName) => {
    dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add('border-brand-blue', 'bg-blue-50/40');
    });
});

['dragleave', 'drop'].forEach((eventName) => {
    dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove('border-brand-blue', 'bg-blue-50/40');
    });
});

dropZone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
        loadSelectedFile(files[0]);
    }
});

function loadSelectedFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Por favor, selecciona un archivo de imagen válido (JPG, PNG, WEBP).');
        return;
    }

    currentFile = file;
    selectedPoints = [];
    currentSvgData = null;
    clearMaskOverlay();
    renderPointMarkers();

    const reader = new FileReader();
    reader.onload = (e) => {
        currentDataUrl = e.target.result;
        selectionImage.src = currentDataUrl;
        originalPreview.src = currentDataUrl;

        dropZone.classList.add('hidden');
        resultsSection.classList.add('hidden');
        loadingState.classList.add('hidden');
        selectionSection.classList.remove('hidden');
    };
    reader.readAsDataURL(file);
}

// 4. INTERACTIVE SAM SELECTION CONTROLS
function setClickMode(label) {
    activeLabel = label;
    if (label === 1) {
        modeIncludeBtn.className = 'px-3 py-1.5 text-xs font-semibold rounded-lg bg-emerald-600 text-white transition-colors';
        modeExcludeBtn.className = 'px-3 py-1.5 text-xs font-semibold rounded-lg text-gray-600 hover:bg-gray-100 transition-colors';
    } else {
        modeExcludeBtn.className = 'px-3 py-1.5 text-xs font-semibold rounded-lg bg-rose-600 text-white transition-colors';
        modeIncludeBtn.className = 'px-3 py-1.5 text-xs font-semibold rounded-lg text-gray-600 hover:bg-gray-100 transition-colors';
    }
}

modeIncludeBtn.addEventListener('click', () => setClickMode(1));
modeExcludeBtn.addEventListener('click', () => setClickMode(0));

function addPointFromPointerEvent(event, forcedLabel = null) {
    if (!currentFile || !selectionImage.naturalWidth || !selectionImage.naturalHeight) return;

    const rect = selectionImage.getBoundingClientRect();
    const relX = (event.clientX - rect.left) / rect.width;
    const relY = (event.clientY - rect.top) / rect.height;

    if (relX < 0 || relX > 1 || relY < 0 || relY > 1) return;

    const origX = Math.round(relX * selectionImage.naturalWidth);
    const origY = Math.round(relY * selectionImage.naturalHeight);
    const label = forcedLabel !== null ? forcedLabel : activeLabel;

    selectedPoints.push({ x: origX, y: origY, relX, relY, label });
    renderPointMarkers();
    requestMaskPreview();
}

selectionStage.addEventListener('click', (e) => {
    addPointFromPointerEvent(e, null);
});

selectionStage.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    addPointFromPointerEvent(e, 0);
});

undoPointBtn.addEventListener('click', () => {
    if (selectedPoints.length === 0) return;
    selectedPoints.pop();
    renderPointMarkers();
    if (selectedPoints.length > 0) {
        requestMaskPreview();
    } else {
        previewRequestId++;
        clearMaskOverlay();
    }
});

clearPointsBtn.addEventListener('click', () => {
    selectedPoints = [];
    previewRequestId++;
    renderPointMarkers();
    clearMaskOverlay();
});

changeImageBtn.addEventListener('click', resetUI);

function clearMaskOverlay() {
    maskOverlay.src = '';
    maskOverlay.classList.add('hidden');
    previewBadge.classList.add('hidden');
}

function renderPointMarkers() {
    pointsLayer.innerHTML = '';
    selectedPoints.forEach((pt) => {
        const marker = document.createElement('div');
        const isInclude = pt.label === 1;
        marker.style.left = `${pt.relX * 100}%`;
        marker.style.top = `${pt.relY * 100}%`;
        marker.className = [
            'absolute -translate-x-1/2 -translate-y-1/2',
            'w-5 h-5 rounded-full border-2 border-white shadow-md',
            'flex items-center justify-center text-[11px] font-bold text-white',
            isInclude ? 'bg-emerald-500' : 'bg-rose-500',
        ].join(' ');
        marker.textContent = isInclude ? '+' : '−';
        pointsLayer.appendChild(marker);
    });

    const count = selectedPoints.length;
    pointsCounter.textContent = count === 1 ? '1 punto seleccionado' : `${count} puntos seleccionados`;
    undoPointBtn.disabled = count === 0;
    clearPointsBtn.disabled = count === 0;
    vectorizeSelectedBtn.disabled = count === 0;
}

function serializePoints() {
    return JSON.stringify(
        selectedPoints.map(({ x, y, label }) => ({ x, y, label }))
    );
}

async function requestMaskPreview() {
    if (!currentFile || selectedPoints.length === 0) return;

    const reqId = ++previewRequestId;
    previewBadge.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', currentFile);
    formData.append('points', serializePoints());

    try {
        const response = await fetch('/api/segment-preview', {
            method: 'POST',
            body: formData,
        });

        if (reqId !== previewRequestId) return;

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `Error en el servidor (${response.status})`);
        }

        const data = await response.json();
        maskOverlay.src = `data:image/png;base64,${data.mask_png_base64}`;
        maskOverlay.classList.remove('hidden');
    } catch (error) {
        if (reqId !== previewRequestId) return;
        console.error('Error previewing segmentation:', error);
        alert(`No se pudo generar la vista previa de segmentación: ${error.message}`);
    } finally {
        if (reqId === previewRequestId) {
            previewBadge.classList.add('hidden');
        }
    }
}

// 5. VECTORIZATION SUBMISSION
vectorizeSelectedBtn.addEventListener('click', () => {
    if (!currentFile || selectedPoints.length === 0) return;
    runVectorization(true);
});

vectorizeAutoBtn.addEventListener('click', () => {
    if (!currentFile) return;
    runVectorization(false);
});

async function runVectorization(useManualPoints) {
    selectionSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    loadingState.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', currentFile);
    if (useManualPoints && selectedPoints.length > 0) {
        formData.append('points', serializePoints());
    }

    try {
        const response = await fetch('/api/vectorize', {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `Error en el servidor (${response.status})`);
        }

        const data = await response.json();
        currentSvgData = data.svg;

        svgContainer.innerHTML = currentSvgData;
        const svgElement = svgContainer.querySelector('svg');
        if (svgElement) {
            svgElement.classList.add('w-full', 'h-full', 'max-h-80');
            svgElement.style.width = '100%';
            svgElement.style.height = '100%';
        }

        loadingState.classList.add('hidden');
        resultsSection.classList.remove('hidden');
    } catch (error) {
        console.error('Error vectorizing image:', error);
        alert(`Ocurrió un error al procesar la imagen: ${error.message}`);
        loadingState.classList.add('hidden');
        selectionSection.classList.remove('hidden');
    }
}

// 6. DOWNLOAD, ADJUST SELECTION, AND RESET
downloadBtn.addEventListener('click', () => {
    if (!currentSvgData) return;

    const blob = new Blob([currentSvgData], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);

    const link = document.createElement('a');
    link.href = url;
    link.download = 'silueta_vectorial.svg';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
});

adjustSelectionBtn.addEventListener('click', () => {
    resultsSection.classList.add('hidden');
    loadingState.classList.add('hidden');
    selectionSection.classList.remove('hidden');
});

resetBtn.addEventListener('click', resetUI);

function resetUI() {
    fileInput.value = '';
    currentFile = null;
    currentDataUrl = null;
    currentSvgData = null;
    selectedPoints = [];
    previewRequestId++;

    selectionImage.src = '';
    originalPreview.src = '';
    svgContainer.innerHTML = '';
    clearMaskOverlay();
    renderPointMarkers();

    selectionSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    loadingState.classList.add('hidden');
    dropZone.classList.remove('hidden');
}
