// script.js — Image preview, drag-and-drop, and form submission handling

document.addEventListener('DOMContentLoaded', () => {

    const fileInput   = document.getElementById('image-input');
    const dropZone    = document.getElementById('drop-zone');
    const previewArea = document.getElementById('preview-area');
    const previewImg  = document.getElementById('preview-img');
    const previewName = document.getElementById('preview-name');
    const previewSize = document.getElementById('preview-size');
    const removeBtn   = document.getElementById('remove-btn');
    const submitBtn   = document.getElementById('submit-btn');
    const uploadForm  = document.getElementById('upload-form');
    const btnText     = document.getElementById('btn-text');
    const btnLoading  = document.getElementById('btn-loading');

    if (!fileInput) return;   // not on upload page — exit early

    // ── Show preview ───────────────────────────────────────────────────────
    function showPreview(file) {
        if (!file) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src   = e.target.result;
            previewName.textContent = file.name;
            previewSize.textContent = formatBytes(file.size);
            previewArea.style.display = 'block';
            dropZone.style.display    = 'none';
            if (submitBtn) {
                submitBtn.disabled = false;
            }
        };
        reader.readAsDataURL(file);
    }

    // ── Clear selection ────────────────────────────────────────────────────
    function clearSelection() {
        fileInput.value  = '';
        previewArea.style.display = 'none';
        dropZone.style.display    = 'block';
        if (submitBtn) submitBtn.disabled = true;
    }

    // ── File input change ──────────────────────────────────────────────────
    fileInput.addEventListener('change', () => {
        if (fileInput.files && fileInput.files[0]) {
            showPreview(fileInput.files[0]);
        }
    });

    // ── Remove button ──────────────────────────────────────────────────────
    if (removeBtn) {
        removeBtn.addEventListener('click', clearSelection);
    }

    // ── Drag-and-drop ──────────────────────────────────────────────────────
    if (dropZone) {
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            const file = e.dataTransfer.files[0];
            if (file) {
                // Set the file on the input element so the form submits it
                const dt = new DataTransfer();
                dt.items.add(file);
                fileInput.files = dt.files;
                showPreview(file);
            }
        });
        // Also open file dialog on click
        dropZone.addEventListener('click', (e) => {
            if (e.target !== fileInput) fileInput.click();
        });
    }

    // ── Form submit — show loading state ───────────────────────────────────
    if (uploadForm) {
        uploadForm.addEventListener('submit', () => {
            if (btnText)    btnText.style.display    = 'none';
            if (btnLoading) btnLoading.style.display = 'inline';
            if (submitBtn)  submitBtn.disabled       = true;
        });
    }

    // ── Utility: format file size ──────────────────────────────────────────
    function formatBytes(bytes) {
        if (bytes < 1024)        return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

    // ── Auto-dismiss flash messages after 5 s ─────────────────────────────
    document.querySelectorAll('.flash').forEach((el) => {
        setTimeout(() => el.remove(), 5000);
    });
});
