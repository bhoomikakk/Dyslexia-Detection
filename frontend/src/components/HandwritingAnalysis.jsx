import React, { useState, useRef, useEffect } from 'react';

const ALLOWED_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];
const ALLOWED_EXT_RE = /\.(jpe?g|png)$/i;
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

export default function HandwritingAnalysis({
  analysisResult,
  onAnalysisComplete,
  onOpenCombined,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [viewMode, setViewMode] = useState('annotated'); // 'annotated' | 'original'

  // Live camera state
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState('');

  const fileInputRef = useRef(null);
  const cameraCaptureInputRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const resultsRef = useRef(null);

  useEffect(() => {
    return () => {
      stopCamera();
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  };

  const validateAndSetFile = (file) => {
    setError('');
    setCameraError('');
    if (!file) return;

    const hasValidType = ALLOWED_TYPES.includes((file.type || '').toLowerCase());
    const hasValidExt = ALLOWED_EXT_RE.test(file.name || '');

    if (!hasValidType && !hasValidExt) {
      setError('Unsupported file type. Please upload or capture a JPG, JPEG, or PNG image.');
      return;
    }

    if (file.size > MAX_SIZE_BYTES) {
      setError('This image is larger than 10 MB. Please choose a smaller JPG or PNG photo.');
      return;
    }

    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }

    const objectUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(objectUrl);
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      validateAndSetFile(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      validateAndSetFile(file);
    }
  };

  const startCamera = async () => {
    setCameraError('');
    setError('');
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      // Fallback to native device capture input on browsers without getUserMedia
      cameraCaptureInputRef.current?.click();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 60);
    } catch {
      setCameraError(
        'Camera access was unavailable or denied. You can still upload a JPG/PNG photo or use your device camera picker.'
      );
    }
  };

  const captureFromCamera = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setCameraError('Camera stream is still starting. Please try again in a moment.');
      return;
    }

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setCameraError('Could not capture photo from camera.');
          return;
        }
        const capturedFile = new File([blob], `handwriting-capture-${Date.now()}.jpg`, {
          type: 'image/jpeg',
        });
        stopCamera();
        validateAndSetFile(capturedFile);
      },
      'image/jpeg',
      0.92
    );
  };

  const handleClear = () => {
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl('');
    setError('');
    onAnalysisComplete(null, '');
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError('Please upload or capture a handwriting image first.');
      return;
    }

    setLoading(true);
    setError('');

    try {
      const body = new FormData();
      body.append('image', selectedFile);

      const response = await fetch('/api/handwriting/analyze', {
        method: 'POST',
        body,
      });

      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.error || 'Could not analyze the handwriting image.');
      }

      setViewMode('annotated');
      onAnalysisComplete(data, previewUrl);

      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 120);
    } catch (err) {
      setError(
        err.message ||
          'Failed to analyze handwriting. Make sure the Flask backend server is running.'
      );
    } finally {
      setLoading(false);
    }
  };

  const statusBadgeClass = (status) => {
    if (status === 'typical') return 'hw-badge hw-badge-typical';
    if (status === 'mild_variation') return 'hw-badge hw-badge-mild';
    return 'hw-badge hw-badge-review';
  };

  const overviewCardClass = (level) => {
    if (level === 'typical') return 'hw-overview-card hw-level-typical';
    if (level === 'mild') return 'hw-overview-card hw-level-mild';
    return 'hw-overview-card hw-level-review';
  };

  const formatMetricLabel = (key) =>
    key
      .replace(/_/g, ' ')
      .replace(/\bpct\b/gi, '(%)')
      .replace(/\bcv\b/gi, '(CV)')
      .replace(/\bdeg\b/gi, '(deg)');

  return (
    <div className="hw-section">
      <div className="hw-intro-banner">
        <div>
          <h3>Handwriting Screening Studio</h3>
          <p>
            Upload or snap a clear photo of 1 to 3 sentences of natural handwriting on plain or lined paper
            (JPG, JPEG, or PNG). Our computer vision &amp; OCR engine checks spacing, alignment, letter shapes,
            and reversal patterns.
          </p>
        </div>
        <span className="hw-pill-tag">Educational Screening Only</span>
      </div>

      {/* Upload & Capture Controls */}
      {!cameraOpen && (
        <div
          className={`hw-dropzone ${isDragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
        >
          <div className="hw-dropzone-icon" aria-hidden="true">
            &#9998;
          </div>
          <h4>Upload or Capture a Handwriting Sample</h4>
          <p className="hw-dropzone-sub">
            Drag and drop a JPG, JPEG, or PNG image here (max 10 MB), or choose an option below.
          </p>

          <div className="hw-upload-actions">
            <button
              type="button"
              className="btn-game-trigger"
              onClick={() => fileInputRef.current?.click()}
            >
              Upload Image
            </button>
            <button
              type="button"
              className="btn-secondary-pill"
              onClick={startCamera}
            >
              Capture with Camera
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={handleFileChange}
            hidden
          />
          <input
            ref={cameraCaptureInputRef}
            type="file"
            accept="image/jpeg,image/png"
            capture="environment"
            onChange={handleFileChange}
            hidden
          />
        </div>
      )}

      {/* Live Camera View */}
      {cameraOpen && (
        <div className="hw-camera-card">
          <div className="hw-camera-header">
            <h4>Camera Capture</h4>
            <button type="button" className="btn-text-close" onClick={stopCamera}>
              Cancel
            </button>
          </div>
          <p className="hw-camera-tip">
            Hold the page steady in bright, even lighting so all words are clearly visible.
          </p>
          <video ref={videoRef} autoPlay playsInline className="hw-video-feed" />
          <div className="hw-upload-actions" style={{ marginTop: '14px' }}>
            <button type="button" className="btn-game-trigger" onClick={captureFromCamera}>
              Take Photo
            </button>
            <button type="button" className="btn-secondary-pill" onClick={stopCamera}>
              Use File Upload Instead
            </button>
          </div>
        </div>
      )}

      {cameraError && (
        <div className="hw-alert hw-alert-error">
          <strong>Camera Notice:</strong> {cameraError}{' '}
          <button
            type="button"
            className="hw-inline-link"
            onClick={() => cameraCaptureInputRef.current?.click()}
          >
            Open device camera picker
          </button>
        </div>
      )}

      {error && (
        <div className="hw-alert hw-alert-error">
          <strong>Validation / Analysis Error:</strong> {error}
        </div>
      )}

      {/* Pre-Analysis Image Preview */}
      {previewUrl && (
        <div className="hw-preview-card">
          <div className="hw-preview-header">
            <div>
              <h4>Selected Handwriting Sample</h4>
              {selectedFile && (
                <span className="hw-file-meta">
                  {selectedFile.name} &bull; {(selectedFile.size / 1024).toFixed(0)} KB
                </span>
              )}
            </div>
            <button type="button" className="btn-secondary-pill" onClick={handleClear}>
              Clear Image
            </button>
          </div>

          <div className="hw-preview-img-wrap">
            <img src={previewUrl} alt="Uploaded handwriting preview" className="hw-preview-img" />
          </div>

          <button
            type="button"
            className="btn-predict"
            onClick={handleAnalyze}
            disabled={loading}
          >
            {loading ? 'Analyzing Handwriting Patterns...' : 'Analyze Handwriting Sample'}
          </button>
        </div>
      )}

      {/* Analysis Results */}
      {analysisResult && (
        <div ref={resultsRef} className="hw-results-container">
          {/* 1. Combined Handwriting Report (CV + Deep Learning) */}
          {analysisResult.combined_handwriting_report && (
            <div className="hw-combined-card">
              <div className="hw-section-title-row">
                <div>
                  <span className="hw-eyebrow">Combined Handwriting Report</span>
                  <h4>{analysisResult.combined_handwriting_report.headline}</h4>
                </div>
                <span className="hw-source-tag hw-source-combined">CV + Deep Learning</span>
              </div>
              <p className="hw-combined-summary">{analysisResult.combined_handwriting_report.summary}</p>
              <p className="hw-limitations-note">
                <strong>Scope &amp; Limitations:</strong> {analysisResult.combined_handwriting_report.limitations}
              </p>
            </div>
          )}

          {/* 2. Deep Learning Model Observations & 3. Letter Pattern Analysis */}
          <div className="hw-dl-grid">
            {/* Deep Learning Binary Dyslexia Screening */}
            <div className="hw-dl-card">
              <div className="hw-section-title-row">
                <div>
                  <span className="hw-eyebrow">Trained Deep Learning Model</span>
                  <h4>Character Morphology Screening</h4>
                </div>
                <span className="hw-source-tag hw-source-dl">Keras CNN / MobileNetV2</span>
              </div>

              {analysisResult.dl_screening ? (
                analysisResult.dl_screening.status === 'insufficient_data' ? (
                  <div className="hw-alert hw-alert-info">
                    <strong>Insufficient Data:</strong> {analysisResult.dl_screening.summary}
                  </div>
                ) : (
                  <div className="hw-dl-body">
                    <div className="hw-dl-status-row">
                      <strong>{analysisResult.dl_screening.label}</strong>
                      <span className="hw-metric-chip">
                        {analysisResult.dl_screening.characters_analyzed} chars analyzed
                      </span>
                    </div>
                    <p className="hw-feature-summary">{analysisResult.dl_screening.summary}</p>
                    <div className="hw-metrics-chips">
                      <span className="hw-metric-chip">
                        Mean Score: <strong>{analysisResult.dl_screening.mean_probability}</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Elevated Crops: <strong>{analysisResult.dl_screening.elevated_character_pct}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Confidence:{' '}
                        <strong>
                          {analysisResult.dl_screening.confidence_supported &&
                          analysisResult.dl_screening.confidence_score != null
                            ? `${analysisResult.dl_screening.confidence_score}% (Calibrated)`
                            : 'Uncalibrated / Experimental'}
                        </strong>
                      </span>
                    </div>
                    <p className="hw-muted-caption">{analysisResult.dl_screening.confidence_note}</p>
                  </div>
                )
              ) : (
                <p className="hw-muted-caption">{analysisResult.dl_message || 'Deep Learning screening unavailable.'}</p>
              )}
            </div>

            {/* 3. Letter Pattern Analysis (Gambo Model) */}
            <div className="hw-dl-card">
              <div className="hw-section-title-row">
                <div>
                  <span className="hw-eyebrow">Trained Letter-Pattern Model</span>
                  <h4>Normal / Reversal / Corrected</h4>
                </div>
                <span className="hw-source-tag hw-source-dl">Gambo 3-Class Model</span>
              </div>

              {analysisResult.letter_pattern_analysis ? (
                analysisResult.letter_pattern_analysis.status === 'insufficient_data' ? (
                  <div className="hw-alert hw-alert-info">
                    <strong>Insufficient Data:</strong> {analysisResult.letter_pattern_analysis.summary}
                  </div>
                ) : (
                  <div className="hw-dl-body">
                    <div className="hw-dl-status-row">
                      <strong>Dominant Pattern: {analysisResult.letter_pattern_analysis.dominant_pattern}</strong>
                      <span className="hw-metric-chip">
                        {analysisResult.letter_pattern_analysis.characters_analyzed} chars analyzed
                      </span>
                    </div>
                    <p className="hw-feature-summary">{analysisResult.letter_pattern_analysis.summary}</p>

                    <div className="hw-pattern-bars">
                      {['Normal', 'Reversal', 'Corrected'].map((cls) => {
                        const pct = analysisResult.letter_pattern_analysis.distribution_pct?.[cls] ?? 0;
                        return (
                          <div key={cls} className="hw-pattern-row">
                            <div className="hw-pattern-label">
                              <span>{cls}</span>
                              <strong>{pct}%</strong>
                            </div>
                            <div className="hw-progress-track">
                              <div
                                className={`hw-progress-fill ${
                                  cls === 'Normal'
                                    ? 'typical'
                                    : cls === 'Corrected'
                                      ? 'mild_variation'
                                      : 'notable_variation'
                                }`}
                                style={{ width: `${Math.max(4, pct)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    <p className="hw-muted-caption">{analysisResult.letter_pattern_analysis.note}</p>
                  </div>
                )
              ) : (
                <p className="hw-muted-caption">Letter-pattern model output unavailable.</p>
              )}
            </div>
          </div>

          {/* 4. Traditional Computer Vision & OCR Observations */}
          <div className={overviewCardClass(analysisResult.overall.screening_level)}>
            <div className="hw-overview-top">
              <div>
                <div className="hw-eyebrow-row">
                  <span className="hw-eyebrow">Traditional Computer Vision &amp; OCR</span>
                  <span className="hw-source-tag hw-source-cv">Rule-Based OpenCV + RapidOCR</span>
                </div>
                <h3>{analysisResult.overall.screening_category}</h3>
                <p>{analysisResult.overall.summary}</p>
              </div>
              <div className="hw-score-dial">
                <div className="hw-score-num">{analysisResult.overall.consistency_score}</div>
                <div className="hw-score-lbl">Consistency / 100</div>
              </div>
            </div>

            {/* Reliability / Confidence Box */}
            <div className="hw-reliability-box">
              <div className="hw-reliability-header">
                <span>
                  Model Reliability:{' '}
                  <strong>
                    {analysisResult.reliability.level} ({analysisResult.reliability.score}%)
                  </strong>
                </span>
                {analysisResult.ocr?.word_count > 0 && (
                  <span className="hw-ocr-pill">
                    OCR Confidence: {analysisResult.ocr.avg_confidence}% ({analysisResult.ocr.word_count} words)
                  </span>
                )}
              </div>
              <div className="hw-reliability-reasons">
                {analysisResult.reliability.reasons.map((r, i) => (
                  <span key={i} className="hw-reason-chip">
                    {r}
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Annotated Visual Overlay + Legend */}
          {analysisResult.annotated_image && (
            <div className="hw-visual-card">
              <div className="hw-visual-header">
                <div>
                  <h4>Visual Indicators &amp; Pattern Overlay</h4>
                  <p>
                    Inspect detected letter boxes, fitted writing baselines, spacing markers, and flagged shapes.
                  </p>
                </div>
                {previewUrl && (
                  <div className="hw-toggle-group">
                    <button
                      type="button"
                      className={`hw-toggle-btn ${viewMode === 'annotated' ? 'active' : ''}`}
                      onClick={() => setViewMode('annotated')}
                    >
                      AI Overlay
                    </button>
                    <button
                      type="button"
                      className={`hw-toggle-btn ${viewMode === 'original' ? 'active' : ''}`}
                      onClick={() => setViewMode('original')}
                    >
                      Original
                    </button>
                  </div>
                )}
              </div>

              <div className="hw-preview-img-wrap">
                <img
                  src={viewMode === 'annotated' ? analysisResult.annotated_image : previewUrl}
                  alt={viewMode === 'annotated' ? 'Annotated handwriting analysis' : 'Original handwriting sample'}
                  className="hw-preview-img"
                />
              </div>

              <div className="hw-legend-grid">
                {analysisResult.visual_legend.map((item, idx) => (
                  <div key={idx} className="hw-legend-item">
                    <span className="hw-legend-swatch" style={{ backgroundColor: item.color }} />
                    <div>
                      <strong>{item.label}</strong>
                      <p>{item.description}</p>
                    </div>
                  </div>
                ))}
              </div>

              {analysisResult.ocr?.recognized_text && (
                <div className="hw-ocr-transcript">
                  <strong>Detected OCR Text Preview:</strong>{' '}
                  <span>&ldquo;{analysisResult.ocr.recognized_text}&rdquo;</span>
                </div>
              )}
            </div>
          )}

          {/* Key Observations */}
          <div className="hw-observations-card">
            <h4>Key Handwriting Observations</h4>
            <ul>
              {analysisResult.observations.map((obs, idx) => (
                <li key={idx}>{obs}</li>
              ))}
            </ul>
          </div>

          {/* 7 Feature Analysis Cards */}
          <div className="hw-section-title-row">
            <h4 className="hw-section-subheading" style={{ marginBottom: 0 }}>
              Detailed Feature Breakdown (7 Rule-Based OpenCV Dimensions)
            </h4>
            <span className="hw-source-tag hw-source-cv">Rule-Based Image Analysis</span>
          </div>
          <div className="hw-features-grid">
            {analysisResult.features.map((feat) => (
              <div key={feat.id} className="hw-feature-card">
                <div className="hw-feature-head">
                  <h5>{feat.title}</h5>
                  <span className={statusBadgeClass(feat.status)}>{feat.status_label}</span>
                </div>

                <div className="hw-progress-track" aria-label={`${feat.title} score ${feat.score} out of 100`}>
                  <div
                    className={`hw-progress-fill ${feat.status}`}
                    style={{ width: `${Math.max(8, feat.score)}%` }}
                  />
                </div>
                <div className="hw-score-caption">Regularity Score: {feat.score}/100</div>

                <p className="hw-feature-summary">{feat.summary}</p>

                <div className="hw-metrics-chips">
                  {Object.entries(feat.metrics || {}).map(([key, val]) => (
                    <span key={key} className="hw-metric-chip">
                      {formatMetricLabel(key)}: <strong>{val}</strong>
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {/* 5. Model Evaluation & Limitations */}
          {analysisResult.model_evaluation && (
            <div className="hw-eval-card">
              <div className="hw-section-title-row">
                <div>
                  <span className="hw-eyebrow">Model Transparency &amp; Held-Out Test Performance</span>
                  <h4>Deep Learning Model Evaluation Information</h4>
                </div>
                <span className="hw-source-tag hw-source-dl">Held-Out Test Metrics</span>
              </div>

              <div className="hw-eval-grid">
                {analysisResult.model_evaluation.dyslexia_classifier?.test_metrics && (
                  <div className="hw-eval-subcard">
                    <h5>Binary Dyslexia Screening Model</h5>
                    <p className="hw-muted-caption">
                      Architecture: <strong>{analysisResult.model_evaluation.dyslexia_classifier.architecture}</strong>
                    </p>
                    <div className="hw-metrics-chips">
                      <span className="hw-metric-chip">
                        Accuracy: <strong>{(analysisResult.model_evaluation.dyslexia_classifier.test_metrics.accuracy * 100).toFixed(1)}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Precision: <strong>{(analysisResult.model_evaluation.dyslexia_classifier.test_metrics.precision * 100).toFixed(1)}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Recall: <strong>{(analysisResult.model_evaluation.dyslexia_classifier.test_metrics.recall * 100).toFixed(1)}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        F1: <strong>{(analysisResult.model_evaluation.dyslexia_classifier.test_metrics.f1_score * 100).toFixed(1)}%</strong>
                      </span>
                      {analysisResult.model_evaluation.dyslexia_classifier.test_metrics.roc_auc != null && (
                        <span className="hw-metric-chip">
                          ROC-AUC: <strong>{analysisResult.model_evaluation.dyslexia_classifier.test_metrics.roc_auc}</strong>
                        </span>
                      )}
                    </div>
                    <p className="hw-muted-caption" style={{ marginTop: '8px' }}>
                      {analysisResult.model_evaluation.dyslexia_classifier.limitation_note}
                    </p>
                  </div>
                )}

                {analysisResult.model_evaluation.letter_pattern_classifier?.test_metrics && (
                  <div className="hw-eval-subcard">
                    <h5>Gambo Letter-Pattern Model (Normal / Reversal / Corrected)</h5>
                    <p className="hw-muted-caption">
                      Architecture: <strong>{analysisResult.model_evaluation.letter_pattern_classifier.architecture}</strong>
                    </p>
                    <div className="hw-metrics-chips">
                      <span className="hw-metric-chip">
                        Accuracy: <strong>{(analysisResult.model_evaluation.letter_pattern_classifier.test_metrics.accuracy * 100).toFixed(1)}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Macro Precision: <strong>{(analysisResult.model_evaluation.letter_pattern_classifier.test_metrics.macro_precision * 100).toFixed(1)}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Macro Recall: <strong>{(analysisResult.model_evaluation.letter_pattern_classifier.test_metrics.macro_recall * 100).toFixed(1)}%</strong>
                      </span>
                      <span className="hw-metric-chip">
                        Macro F1: <strong>{(analysisResult.model_evaluation.letter_pattern_classifier.test_metrics.macro_f1_score * 100).toFixed(1)}%</strong>
                      </span>
                    </div>
                    <p className="hw-muted-caption" style={{ marginTop: '8px' }}>
                      {analysisResult.model_evaluation.letter_pattern_classifier.limitation_note}
                    </p>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Educational Disclaimer */}
          <div className="hw-disclaimer-box">
            <strong>Important Screening Notice:</strong> {analysisResult.disclaimer}
          </div>

          {/* Link to Combined Dashboard */}
          <div className="hw-next-action">
            <button type="button" className="btn-predict" onClick={onOpenCombined}>
              View Combined Assessment Dashboard &amp; Student Report
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
