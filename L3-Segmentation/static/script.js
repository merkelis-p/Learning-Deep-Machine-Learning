
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const error = document.getElementById('error');
const opacitySlider = document.getElementById('opacitySlider');
const opacityValue = document.getElementById('opacityValue');
const opacityControl = document.getElementById('opacityControl');
const sliderDivider = document.getElementById('sliderDivider');
const overlaySourceControl = document.getElementById('overlaySourceControl');
const originalModeControl = document.getElementById('originalModeControl');
const segmentationModeControl = document.getElementById('segmentationModeControl');
const compareModeControl = document.getElementById('compareModeControl');
const galleryGrid = document.getElementById('galleryGrid');
const loadMoreBtn = document.getElementById('loadMoreBtn');

const originalImage = document.getElementById('originalImage');
const segmentationOverlay = document.getElementById('segmentationOverlay');
const originalImageSBS = document.getElementById('originalImageSBS');
const segmentationImageSBS = document.getElementById('segmentationImageSBS');
const processingOverlay = document.getElementById('processingOverlay');

const singleView = document.getElementById('singleView');
const sideBySideView = document.getElementById('sideBySideView');

const dominantClass = document.getElementById('dominantClass');
const dominantCoverage = document.getElementById('dominantCoverage');
const totalClasses = document.getElementById('totalClasses');
const imageSize = document.getElementById('imageSize');
const legend = document.getElementById('legend');
const legendContent = document.getElementById('legendContent');

const metricsGrid = document.getElementById('metricsGrid');
const pixelAccuracy = document.getElementById('pixelAccuracy');
const meanIoU = document.getElementById('meanIoU');
const bestClassIoU = document.getElementById('bestClassIoU');
const worstClassIoU = document.getElementById('worstClassIoU');

const classTooltip = document.getElementById('classTooltip');
const tooltipColor = document.getElementById('tooltipColor');
const tooltipClass = document.getElementById('tooltipClass');
const tooltipPercentage = document.getElementById('tooltipPercentage');

const classTooltipRight = document.getElementById('classTooltipRight');
const tooltipColorRight = document.getElementById('tooltipColorRight');
const tooltipClassRight = document.getElementById('tooltipClassRight');
const tooltipPercentageRight = document.getElementById('tooltipPercentageRight');

let currentViewMode = 'overlay';
let segmentationMaskSrc = '';
let groundTruthMaskSrc = '';
let preprocessedImageSrc = '';
let originalImageSrc = '';
let currentOverlaySource = 'predicted';
let currentOriginalTooltipSource = 'predicted';
let currentSegmentationImageType = 'predicted';
let currentCompareTooltipSource = 'predicted';  // Single tooltip source for both images in compare mode
let leftImageSelection = 'original';
let rightImageSelection = 'predicted';
let groundTruthClassMap = null;
let groundTruthClassMapDimensions = null;
let legendExpanded = true;
let classMap = null;
let classMapDimensions = null;
let currentClassDetails = null;
let groundTruthClassDetails = null;
let currentImageFilename = null;
let hasGroundTruth = false;
let currentMetrics = null;
let galleryOffset = 0;
const galleryLimit = 30;
let isProcessing = false;

uploadArea.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', handleFile);

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('border-gray-900', 'bg-gray-50');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('border-gray-900', 'bg-gray-50');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('border-gray-900', 'bg-gray-50');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        fileInput.files = files;
        handleFile();
    }
});

opacitySlider.addEventListener('input', (e) => {
    const opacity = e.target.value / 100;
    const percent = e.target.value;
    segmentationOverlay.style.opacity = opacity;
    opacityValue.textContent = percent + '%';
    
    // Update slider gradient
    const gradient = `linear-gradient(to right, #111827 0%, #111827 ${percent}%, #e5e7eb ${percent}%, #e5e7eb 100%)`;
    opacitySlider.style.background = gradient;
});

// Custom Dropdown Component Logic
function initializeDropdown(dropdownElement, onSelect) {
    const trigger = dropdownElement.querySelector('.custom-dropdown-trigger');
    const menu = dropdownElement.querySelector('.custom-dropdown-menu');
    const label = dropdownElement.querySelector('.custom-dropdown-label');
    const options = dropdownElement.querySelectorAll('.custom-dropdown-option');
    
    trigger.addEventListener('click', (e) => {
        e.stopPropagation();
        const isOpen = menu.classList.contains('open');
        
        // Close all other dropdowns
        document.querySelectorAll('.custom-dropdown-menu.open').forEach(m => {
            if (m !== menu) {
                m.classList.remove('open');
                m.previousElementSibling.classList.remove('open');
            }
        });
        
        if (isOpen) {
            menu.classList.remove('open');
            trigger.classList.remove('open');
        } else {
            menu.classList.add('open');
            trigger.classList.add('open');
        }
    });
    
    options.forEach(option => {
        option.addEventListener('click', (e) => {
            e.stopPropagation();
            const value = option.dataset.value;
            
            // Update selected state
            options.forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            
            // Update label
            label.textContent = option.textContent;
            
            // Close menu
            menu.classList.remove('open');
            trigger.classList.remove('open');
            
            // Callback
            if (onSelect) onSelect(value);
        });
    });
}

// Close dropdowns when clicking outside
document.addEventListener('click', () => {
    document.querySelectorAll('.custom-dropdown-menu.open').forEach(menu => {
        menu.classList.remove('open');
        menu.previousElementSibling.classList.remove('open');
    });
});

// Initialize Overlay Source Dropdown
const overlaySourceDropdown = document.getElementById('overlaySourceDropdown');
initializeDropdown(overlaySourceDropdown, (value) => {
    currentOverlaySource = value;
    if (value === 'groundtruth' && groundTruthMaskSrc) {
        segmentationOverlay.src = groundTruthMaskSrc;
        segmentationImageSBS.src = groundTruthMaskSrc;
    } else if (value === 'predicted' && segmentationMaskSrc) {
        segmentationOverlay.src = segmentationMaskSrc;
        segmentationImageSBS.src = segmentationMaskSrc;
    }
});

// Initialize Original Mode Tooltip Source Dropdown
const originalTooltipSourceDropdown = document.getElementById('originalTooltipSourceDropdown');
initializeDropdown(originalTooltipSourceDropdown, (value) => {
    currentOriginalTooltipSource = value;
    // Tooltip will automatically use the new source on next hover
});

// Initialize Segmentation Mode Image Type Dropdown
const segmentationImageTypeDropdown = document.getElementById('segmentationImageTypeDropdown');
initializeDropdown(segmentationImageTypeDropdown, (value) => {
    currentSegmentationImageType = value;
    // Update the displayed segmentation mask
    if (currentViewMode === 'segmentation') {
        if (value === 'groundtruth' && groundTruthMaskSrc) {
            segmentationOverlay.src = groundTruthMaskSrc;
        } else if (value === 'predicted' && segmentationMaskSrc) {
            segmentationOverlay.src = segmentationMaskSrc;
        }
    }
});

// Initialize Left Image Dropdown
const leftImageDropdown = document.getElementById('leftImageDropdown');
initializeDropdown(leftImageDropdown, (value) => {
    leftImageSelection = value;
    updateCompareImage('left', value);
});

// Initialize Right Image Dropdown
const rightImageDropdown = document.getElementById('rightImageDropdown');
initializeDropdown(rightImageDropdown, (value) => {
    rightImageSelection = value;
    updateCompareImage('right', value);
});

// Initialize Compare Mode Tooltip Source Dropdown
const compareTooltipSourceDropdown = document.getElementById('compareTooltipSourceDropdown');
initializeDropdown(compareTooltipSourceDropdown, (value) => {
    currentCompareTooltipSource = value;
    // Tooltip will automatically use the new source on next hover for both images
});

function updateCompareImage(side, imageType) {
    const imgElement = side === 'left' ? originalImageSBS : segmentationImageSBS;
    
    console.log(`Updating ${side} image to ${imageType}`);
    
    switch(imageType) {
        case 'original':
            imgElement.src = originalImageSrc;
            console.log('  -> Using originalImageSrc');
            break;
        case 'predicted':
            imgElement.src = segmentationMaskSrc;
            console.log('  -> Using segmentationMaskSrc');
            break;
        case 'groundtruth':
            imgElement.src = groundTruthMaskSrc;
            console.log('  -> Using groundTruthMaskSrc');
            break;
        case 'preprocessed':
            imgElement.src = preprocessedImageSrc;
            console.log('  -> Using preprocessedImageSrc:', preprocessedImageSrc?.substring(0, 50));
            break;
    }
}

// Click and hover handlers for class detection
function setupImageClickHandler(imageElement, tooltipElement, getDataSource) {
    // Use client coordinates to avoid scroll offset issues.
    // Show tooltip on mousemove, hide cursor and position tooltip at cursor
    
    imageElement.addEventListener('mousemove', (e) => {
        const dataSource = getDataSource ? getDataSource() : {
            classMap: currentOverlaySource === 'groundtruth' ? groundTruthClassMap : classMap,
            classMapDimensions: currentOverlaySource === 'groundtruth' ? groundTruthClassMapDimensions : classMapDimensions,
            classDetails: currentOverlaySource === 'groundtruth' ? groundTruthClassDetails : currentClassDetails
        };
        
        if (!dataSource.classMap || !dataSource.classMapDimensions || !dataSource.classDetails) return;

        const rect = imageElement.getBoundingClientRect();
        const x = Math.floor((e.clientX - rect.left) / rect.width * dataSource.classMapDimensions.width);
        const y = Math.floor((e.clientY - rect.top) / rect.height * dataSource.classMapDimensions.height);

        const index = y * dataSource.classMapDimensions.width + x;
        const classId = dataSource.classMap[index];

        const classInfo = dataSource.classDetails.find(c => c.name === getClassName(classId));

        if (classInfo) {
            updateTooltip(e.clientX, e.clientY, classInfo, tooltipElement);
        }
    });

    imageElement.addEventListener('mouseleave', () => {
        hideTooltip(tooltipElement);
    });
}

function updateTooltip(clientX, clientY, classInfo, tooltipElement) {
    const tooltip = tooltipElement || classTooltip;
    const colorEl = tooltip.querySelector('[id^="tooltipColor"]');
    const classEl = tooltip.querySelector('[id^="tooltipClass"]');
    const percentageEl = tooltip.querySelector('[id^="tooltipPercentage"]');
    
    colorEl.style.background = classInfo.color;
    classEl.textContent = classInfo.name;
    percentageEl.textContent = `${classInfo.percentage}% of image`;
    
    positionTooltipAtCursor(clientX, clientY, tooltip);
    
    if (!tooltip.classList.contains('show')) {
        tooltip.classList.add('show');
    }
}

function hideTooltip(tooltipElement) {
    const tooltip = tooltipElement || classTooltip;
    tooltip.classList.remove('show');
    // Force hide by setting display none after animation
    setTimeout(() => {
        if (!tooltip.classList.contains('show')) {
            tooltip.style.display = 'none';
        }
    }, 200);
}

function positionTooltipAtCursor(clientX, clientY, tooltipElement) {
    const tooltip = tooltipElement || classTooltip;
    // Position tooltip right at cursor position
    const offset = 4; // Very small offset to keep tooltip close to cursor

    // Display tooltip off-screen briefly to measure its size
    tooltip.style.visibility = 'hidden';
    tooltip.style.display = 'block';
    const tooltipRect = tooltip.getBoundingClientRect();
    tooltip.style.visibility = '';

    let tooltipX = clientX + offset;
    let tooltipY = clientY + offset;

    const viewportWidth = window.innerWidth;
    const viewportHeight = window.innerHeight;

    // Flip to left if overflowing right
    if (tooltipX + tooltipRect.width > viewportWidth - 8) {
        tooltipX = clientX - tooltipRect.width - offset;
    }

    // Flip to top if overflowing bottom
    if (tooltipY + tooltipRect.height > viewportHeight - 8) {
        tooltipY = clientY - tooltipRect.height - offset;
    }

    // Clamp to viewport
    tooltipX = Math.max(8, Math.min(tooltipX, viewportWidth - tooltipRect.width - 8));
    tooltipY = Math.max(8, Math.min(tooltipY, viewportHeight - tooltipRect.height - 8));

    tooltip.style.left = tooltipX + 'px';
    tooltip.style.top = tooltipY + 'px';
}

const classNames = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
    'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider',
    'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'
];

function getClassName(classId) {
    return classId < classNames.length ? classNames[classId] : `class_${classId}`;
}

// Setup tooltips for single view (uses overlay source)
setupImageClickHandler(originalImage, classTooltip, () => {
    // Determine data source based on current view mode
    let tooltipSource = currentOverlaySource;
    
    if (currentViewMode === 'original') {
        tooltipSource = currentOriginalTooltipSource;
    } else if (currentViewMode === 'segmentation') {
        tooltipSource = currentSegmentationImageType;
    }
    
    return {
        classMap: tooltipSource === 'groundtruth' ? groundTruthClassMap : classMap,
        classMapDimensions: tooltipSource === 'groundtruth' ? groundTruthClassMapDimensions : classMapDimensions,
        classDetails: tooltipSource === 'groundtruth' ? groundTruthClassDetails : currentClassDetails
    };
});

// Setup tooltips for compare view - both use the same tooltip source
setupImageClickHandler(originalImageSBS, classTooltip, () => {
    // Use the single compare mode tooltip source for both images
    if (currentCompareTooltipSource === 'groundtruth') {
        return { classMap: groundTruthClassMap, classMapDimensions: groundTruthClassMapDimensions, classDetails: groundTruthClassDetails };
    } else {
        return { classMap, classMapDimensions, classDetails: currentClassDetails };
    }
});

setupImageClickHandler(segmentationImageSBS, classTooltipRight, () => {
    // Use the single compare mode tooltip source for both images
    if (currentCompareTooltipSource === 'groundtruth') {
        return { classMap: groundTruthClassMap, classMapDimensions: groundTruthClassMapDimensions, classDetails: groundTruthClassDetails };
    } else {
        return { classMap, classMapDimensions, classDetails: currentClassDetails };
    }
});

// Load initial gallery images
loadGalleryImages();

async function loadGalleryImages() {
    // Add skeleton loaders (30 to match galleryLimit)
    for (let i = 0; i < 30; i++) {
        const skeleton = document.createElement('div');
        skeleton.className = 'gallery-item skeleton';
        skeleton.dataset.skeleton = 'true';
        galleryGrid.appendChild(skeleton);
    }

    try {
        const response = await fetch(`/list-images?offset=${galleryOffset}&limit=${galleryLimit}`);
        const data = await response.json();

        // Remove skeletons
        document.querySelectorAll('[data-skeleton="true"]').forEach(el => el.remove());

        // Add images
        data.images.forEach(imageName => {
            const item = document.createElement('div');
            item.className = 'gallery-item';
            item.innerHTML = `<img src="/frankfurt/${imageName}" alt="${imageName}" loading="lazy">`;
            item.onclick = () => loadSampleImage(imageName);
            galleryGrid.appendChild(item);
        });

        galleryOffset += data.images.length;

        if (data.hasMore) {
            loadMoreBtn.style.display = 'block';
        } else {
            loadMoreBtn.style.display = 'none';
        }
    } catch (err) {
        console.error('Error loading gallery:', err);
        document.querySelectorAll('[data-skeleton="true"]').forEach(el => el.remove());
        showError('Error loading gallery images');
    }
}

async function loadMoreImages() {
    loadMoreBtn.disabled = true;
    loadMoreBtn.textContent = 'Loading...';
    await loadGalleryImages();
    loadMoreBtn.disabled = false;
    loadMoreBtn.textContent = 'Load More Images';
}

async function loadSampleImage(imageName) {
    try {
        currentImageFilename = imageName;
        const response = await fetch(`/frankfurt/${imageName}`);
        const blob = await response.blob();
        const file = new File([blob], imageName, { type: 'image/png' });
        
        const reader = new FileReader();
        reader.onload = async (e) => {
            originalImage.src = e.target.result;
            originalImageSBS.src = e.target.result;
            previewContainer.classList.remove('hidden');
            uploadArea.classList.add('hidden');
            // hide gallery when previewing a selected image
            const gallerySection = document.getElementById('gallerySection');
            if (gallerySection) gallerySection.style.display = 'none';
            
            // Load ground truth in parallel with prediction
            loadGroundTruth(imageName);
            predictImage(file, imageName);
        };
        reader.readAsDataURL(file);
    } catch (err) {
        showError('Error loading sample image: ' + err.message);
    }
}

async function loadGroundTruth(imageName) {
    try {
        const response = await fetch(`/api/ground-truth/${imageName}`);
        const data = await response.json();
        
        if (data.has_ground_truth) {
            hasGroundTruth = true;
            groundTruthMaskSrc = data.ground_truth_mask;
            groundTruthClassDetails = data.class_details;
            groundTruthClassMap = data.class_map;
            groundTruthClassMapDimensions = data.class_map_dimensions;
            
            // Show ground truth option in all dropdowns
            document.querySelectorAll('[data-value="groundtruth"]').forEach(opt => {
                opt.style.display = 'block';
            });
        } else {
            hasGroundTruth = false;
            groundTruthMaskSrc = '';
            groundTruthClassDetails = null;
            groundTruthClassMap = null;
            groundTruthClassMapDimensions = null;
            
            // Hide ground truth option in all dropdowns
            document.querySelectorAll('[data-value="groundtruth"]').forEach(opt => {
                opt.style.display = 'none';
            });
        }
        
        // Update controls visibility to show new dropdowns if needed
        updateControlsVisibility();
    } catch (err) {
        console.error('Error loading ground truth:', err);
        hasGroundTruth = false;
    }
}

function handleFile() {
    const file = fileInput.files[0];
    if (!file) return;
    
    if (!file.type.startsWith('image/')) {
        showError('Please upload an image file');
        return;
    }
    
    if (file.size > 10 * 1024 * 1024) {
        showError('File size must be less than 10MB');
        return;
    }
    
    // Clear ground truth for uploaded images
    currentImageFilename = null;
    hasGroundTruth = false;
    groundTruthMaskSrc = '';
    currentMetrics = null;
    
    const reader = new FileReader();
    reader.onload = (e) => {
        originalImage.src = e.target.result;
        originalImageSBS.src = e.target.result;
        previewContainer.classList.remove('hidden');
        uploadArea.classList.add('hidden');
        const gallerySection = document.getElementById('gallerySection');
        if (gallerySection) gallerySection.style.display = 'none';
        predictImage(file, null);
    };
    reader.readAsDataURL(file);
}

async function predictImage(file, filename = null) {
    isProcessing = true;
    updateControlsVisibility();
    error.classList.add('hidden');
    legend.classList.add('hidden');
    metricsGrid.classList.add('hidden');
    segmentationOverlay.style.display = 'none';
    processingOverlay.style.display = 'flex';
    
    const formData = new FormData();
    formData.append('file', file);
    if (filename) {
        formData.append('filename', filename);
    }
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            // Store metrics if available
            if (data.has_ground_truth && data.metrics) {
                currentMetrics = data.metrics;
            } else {
                currentMetrics = null;
            }
            displayResults(data);
        } else {
            showError(data.error || 'Segmentation failed');
        }
    } catch (err) {
        showError('Network error: ' + err.message);
    } finally {
        isProcessing = false;
        updateControlsVisibility();
        processingOverlay.style.display = 'none';
    }
}

function displayResults(data) {
    segmentationMaskSrc = data.segmentation_mask;
    classMap = data.class_map;
    classMapDimensions = data.class_map_dimensions;
    currentClassDetails = data.class_details;
    
    // Store original and preprocessed images
    originalImageSrc = originalImage.src;
    preprocessedImageSrc = data.preprocessed_image || originalImageSrc;
    
    // Debug log to verify preprocessed image
    console.log('Preprocessed image received:', preprocessedImageSrc ? 'YES' : 'NO');
    console.log('Preprocessed length:', preprocessedImageSrc?.length);
    
    segmentationOverlay.src = segmentationMaskSrc;
    segmentationImageSBS.src = segmentationMaskSrc;
    segmentationOverlay.style.display = 'block';
    
    dominantClass.textContent = data.prediction.charAt(0).toUpperCase() + data.prediction.slice(1);
    dominantCoverage.textContent = `${(data.confidence * 100).toFixed(1)}% coverage`;
    totalClasses.textContent = data.segmentation_info.total_classes_detected;
    imageSize.textContent = data.segmentation_info.image_size.replace('x', ' × ');
    
    // Display metrics if ground truth available
    if (currentMetrics) {
        pixelAccuracy.textContent = currentMetrics.pixel_accuracy.toFixed(1) + '%';
        meanIoU.textContent = currentMetrics.mean_iou.toFixed(1) + '%';
        
        // Find best and worst class IoU
        const perClassIoU = currentMetrics.per_class_iou;
        const classes = Object.entries(perClassIoU).sort((a, b) => b[1] - a[1]);
        if (classes.length > 0) {
            const best = classes[0];
            const worst = classes[classes.length - 1];
            bestClassIoU.textContent = `${best[0]}: ${best[1].toFixed(1)}%`;
            worstClassIoU.textContent = `Worst: ${worst[0]} (${worst[1].toFixed(1)}%)`;
        }
        
        metricsGrid.classList.remove('hidden');
    } else {
        metricsGrid.classList.add('hidden');
    }
    
    // Build legend with comparison if ground truth available
    if (data.class_details && data.class_details.length > 0) {
        legendContent.innerHTML = '';
        data.class_details.forEach(cls => {
            const item = document.createElement('div');
            
            // Find matching ground truth class if available
            let gtPercentage = null;
            if (groundTruthClassDetails) {
                const gtClass = groundTruthClassDetails.find(c => c.name === cls.name);
                if (gtClass) gtPercentage = gtClass.percentage;
            }
            
            // Build HTML with comparison if ground truth exists
            let contentHTML = `
                <div class="w-8 h-8 rounded border border-gray-300 flex-shrink-0" style="background: ${cls.color};"></div>
                <div class="flex-1 min-w-0">
                    <div class="font-medium text-gray-900 text-sm capitalize truncate">${cls.name}</div>
                    ${gtPercentage !== null ? `<div class="text-xs text-gray-500">GT: ${gtPercentage}%</div>` : ''}
                </div>
                <div class="text-right">
                    <div class="text-sm font-semibold text-gray-900">${cls.percentage}%</div>
                    ${gtPercentage !== null ? `<div class="text-xs ${Math.abs(cls.percentage - gtPercentage) > 5 ? 'text-red-600' : 'text-green-600'}">${cls.percentage > gtPercentage ? '+' : ''}${(cls.percentage - gtPercentage).toFixed(1)}%</div>` : ''}
                </div>
            `;
            
            item.className = 'flex items-center gap-3 bg-white border border-gray-200 p-3 rounded-lg hover:border-gray-300 transition-colors';
            item.innerHTML = contentHTML;
            legendContent.appendChild(item);
        });
        legend.classList.remove('hidden');
    }
    
    updateControlsVisibility();
    setViewMode(currentViewMode);
}

function updateControlsVisibility() {
    // Hide all mode-specific controls first
    opacityControl.style.display = 'none';
    sliderDivider.style.display = 'none';
    originalModeControl.style.display = 'none';
    segmentationModeControl.style.display = 'none';
    compareModeControl.style.display = 'none';
    
    if (isProcessing || !segmentationMaskSrc) {
        return;
    }
    
    // Show controls based on current view mode
    if (currentViewMode === 'overlay') {
        opacityControl.style.display = 'block';
        sliderDivider.style.display = 'block';
        
        // Show overlay source selector only if ground truth is available
        if (hasGroundTruth && groundTruthMaskSrc) {
            overlaySourceControl.style.display = 'block';
        } else {
            overlaySourceControl.style.display = 'none';
        }
    } else if (currentViewMode === 'original' && hasGroundTruth && groundTruthMaskSrc) {
        // Show tooltip source selector in original mode when ground truth available
        originalModeControl.style.display = 'block';
        sliderDivider.style.display = 'block';
    } else if (currentViewMode === 'segmentation' && hasGroundTruth && groundTruthMaskSrc) {
        // Show image type selector in segmentation mode when ground truth available
        segmentationModeControl.style.display = 'block';
        sliderDivider.style.display = 'block';
    } else if (currentViewMode === 'sidebyside' && hasGroundTruth && groundTruthMaskSrc) {
        // Show tooltip source selector in compare mode when ground truth available
        compareModeControl.style.display = 'block';
        sliderDivider.style.display = 'block';
    }
}

function setViewMode(mode) {
    currentViewMode = mode;
    
    document.querySelectorAll('.view-option').forEach(btn => {
        btn.classList.remove('active', 'bg-gray-900', 'text-white', 'border-gray-900');
        btn.classList.add('border-gray-300', 'text-gray-700');
        if (btn.dataset.mode === mode) {
            btn.classList.remove('border-gray-300', 'text-gray-700');
            btn.classList.add('active', 'bg-gray-900', 'text-white', 'border-gray-900');
        }
    });
    
    singleView.classList.add('hidden');
    sideBySideView.classList.add('hidden');
    
    switch(mode) {
        case 'original':
            singleView.classList.remove('hidden');
            segmentationOverlay.style.display = 'none';
            break;
            
        case 'segmentation':
            singleView.classList.remove('hidden');
            originalImage.style.display = 'none';
            segmentationOverlay.style.display = 'block';
            segmentationOverlay.style.opacity = '1';
            // Apply the current segmentation image type selection
            if (currentSegmentationImageType === 'groundtruth' && groundTruthMaskSrc) {
                segmentationOverlay.src = groundTruthMaskSrc;
            } else {
                segmentationOverlay.src = segmentationMaskSrc;
            }
            setTimeout(() => originalImage.style.display = 'block', 10);
            break;
            
        case 'overlay':
            singleView.classList.remove('hidden');
            segmentationOverlay.style.display = 'block';
            segmentationOverlay.style.opacity = opacitySlider.value / 100;
            // Apply the current overlay source selection
            if (currentOverlaySource === 'groundtruth' && groundTruthMaskSrc) {
                segmentationOverlay.src = groundTruthMaskSrc;
            } else {
                segmentationOverlay.src = segmentationMaskSrc;
            }
            break;
            
        case 'sidebyside':
            sideBySideView.classList.remove('hidden');
            break;
    }

    updateControlsVisibility();
}

function toggleLegend() {
    legendExpanded = !legendExpanded;
    legendContent.style.display = legendExpanded ? 'grid' : 'none';
    document.getElementById('legendToggle').textContent = legendExpanded ? 'Collapse ▲' : 'Expand ▼';
}

function showError(message) {
    error.textContent = message;
    error.classList.remove('hidden');
    setTimeout(() => error.classList.add('hidden'), 5000);
}

function reset() {
    fileInput.value = '';
    previewContainer.classList.add('hidden');
    uploadArea.classList.remove('hidden');
    legend.classList.add('hidden');
    metricsGrid.classList.add('hidden');
    error.classList.add('hidden');
    opacitySlider.value = 50;
    opacityValue.textContent = '50%';
    opacitySlider.style.background = 'linear-gradient(to right, #111827 0%, #111827 50%, #e5e7eb 50%, #e5e7eb 100%)';
    
    // Reset dropdown selections
    currentOverlaySource = 'predicted';
    currentOriginalTooltipSource = 'predicted';
    currentSegmentationImageType = 'predicted';
    currentCompareTooltipSource = 'predicted';
    leftImageSelection = 'original';
    rightImageSelection = 'predicted';
    
    // Reset dropdown UI
    document.querySelectorAll('.custom-dropdown-option').forEach(opt => {
        opt.classList.remove('selected');
    });
    document.querySelector('#overlaySourceDropdown [data-value="predicted"]')?.classList.add('selected');
    document.querySelector('#overlaySourceDropdown .custom-dropdown-label').textContent = 'Predicted Segmentation';
    document.querySelector('#originalTooltipSourceDropdown [data-value="predicted"]')?.classList.add('selected');
    document.querySelector('#originalTooltipSourceDropdown .custom-dropdown-label').textContent = 'Predicted Segmentation';
    document.querySelector('#segmentationImageTypeDropdown [data-value="predicted"]')?.classList.add('selected');
    document.querySelector('#segmentationImageTypeDropdown .custom-dropdown-label').textContent = 'Predicted Segmentation';
    document.querySelector('#compareTooltipSourceDropdown [data-value="predicted"]')?.classList.add('selected');
    document.querySelector('#compareTooltipSourceDropdown .custom-dropdown-label').textContent = 'Predicted Segmentation';
    document.querySelector('#leftImageDropdown [data-value="original"]')?.classList.add('selected');
    document.querySelector('#leftImageDropdown .custom-dropdown-label').textContent = 'Original';
    document.querySelector('#rightImageDropdown [data-value="predicted"]')?.classList.add('selected');
    document.querySelector('#rightImageDropdown .custom-dropdown-label').textContent = 'Predicted Segmentation';
    
    // Hide ground truth options
    document.querySelectorAll('[data-value="groundtruth"]').forEach(opt => {
        opt.style.display = 'none';
    });
    
    currentViewMode = 'overlay';
    legendExpanded = true;
    classMap = null;
    classMapDimensions = null;
    currentClassDetails = null;
    groundTruthClassDetails = null;
    groundTruthClassMap = null;
    groundTruthClassMapDimensions = null;
    segmentationMaskSrc = '';
    groundTruthMaskSrc = '';
    preprocessedImageSrc = '';
    originalImageSrc = '';
    currentImageFilename = null;
    hasGroundTruth = false;
    currentMetrics = null;
    isProcessing = false;
    classTooltip.classList.remove('show');
    classTooltipRight.classList.remove('show');
    
    // Clear image sources to prevent reuse
    originalImage.src = '';
    segmentationOverlay.src = '';
    originalImageSBS.src = '';
    segmentationImageSBS.src = '';
    
    // Show gallery again
    const gallerySection = document.getElementById('gallerySection');
    if (gallerySection) gallerySection.style.display = '';
    
    document.querySelectorAll('.view-option').forEach(btn => {
        btn.classList.remove('active', 'bg-gray-900', 'text-white', 'border-gray-900');
        btn.classList.add('border-gray-300', 'text-gray-700');
        if (btn.dataset.mode === 'overlay') {
            btn.classList.remove('border-gray-300', 'text-gray-700');
            btn.classList.add('active', 'bg-gray-900', 'text-white', 'border-gray-900');
        }
    });
}
