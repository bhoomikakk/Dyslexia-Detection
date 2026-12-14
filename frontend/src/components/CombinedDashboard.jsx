import React, { useState, useEffect } from 'react';

export default function CombinedDashboard({
  gameResult,
  handwritingResult,
  onNavigate,
}) {
  const [combined, setCombined] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const hasGame = Boolean(gameResult && gameResult.success);
  const hasHandwriting = Boolean(handwritingResult && handwritingResult.success);

  useEffect(() => {
    if (!hasGame && !hasHandwriting) {
      setCombined(null);
      setError('');
      return;
    }

    let cancelled = false;
    const fetchCombined = async () => {
      setLoading(true);
      setError('');
      try {
        const response = await fetch('/api/combined-assessment', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            game_result: hasGame ? gameResult : null,
            handwriting_result: hasHandwriting ? handwritingResult : null,
          }),
        });
        const data = await response.json();
        if (!response.ok || !data.success) {
          throw new Error(data.error || 'Could not generate combined screening report.');
        }
        if (!cancelled) {
          setCombined(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || 'Unable to load combined assessment observations.');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    fetchCombined();
    return () => {
      cancelled = true;
    };
  }, [hasGame, hasHandwriting, gameResult, handwritingResult]);

  if (!hasGame && !hasHandwriting) {
    return (
      <div className="cd-empty-state">
        <h3>Combined Assessment Dashboard</h3>
        <p>
          Complete either the <strong>Game Assessment</strong> or the <strong>Handwriting Analysis</strong> (or
          both!) to view your combined screening observations and a student-friendly summary report.
        </p>
        <div className="hw-upload-actions">
          <button
            type="button"
            className="btn-game-trigger"
            onClick={() => onNavigate('game')}
          >
            Go to Game Assessment
          </button>
          <button
            type="button"
            className="btn-secondary-pill"
            onClick={() => onNavigate('handwriting')}
          >
            Go to Handwriting Analysis
          </button>
        </div>
      </div>
    );
  }

  const badgeClass = (badge) => {
    if (badge === 'typical') return 'hw-badge hw-badge-typical';
    if (badge === 'mild') return 'hw-badge hw-badge-mild';
    return 'hw-badge hw-badge-review';
  };

  return (
    <div className="cd-container">
      {/* Side-by-Side Assessment Module Summary */}
      <div className="cd-summary-grid">
        {/* Game Assessment Card */}
        <div className="cd-module-card">
          <div className="cd-module-header">
            <h4>1. Game-Based Assessment</h4>
            <span className={hasGame ? 'hw-badge hw-badge-typical' : 'hw-badge hw-badge-neutral'}>
              {hasGame ? 'Completed' : 'Pending'}
            </span>
          </div>

          {hasGame ? (
            <div className="cd-module-body">
              <div className="cd-kpi-row">
                <span className="cd-kpi-label">Screening Indicator</span>
                <strong className={gameResult.prediction === 'Dyslexic' ? 'text-danger' : 'text-success'}>
                  {gameResult.prediction === 'Dyslexic' ? 'Elevated Risk Indicators' : 'Typical Range'}
                </strong>
              </div>
              {gameResult.metrics && (
                <div className="cd-mini-stats">
                  <div>
                    <span>Accuracy</span>
                    <strong>{(Number(gameResult.metrics.Avg_Accuracy || 0) * 100).toFixed(1)}%</strong>
                  </div>
                  <div>
                    <span>Miss Rate</span>
                    <strong>{(Number(gameResult.metrics.Avg_Missrate || 0) * 100).toFixed(1)}%</strong>
                  </div>
                  <div>
                    <span>Avg Score</span>
                    <strong>{gameResult.metrics.Avg_Score}</strong>
                  </div>
                </div>
              )}
              <button
                type="button"
                className="btn-secondary-pill cd-card-btn"
                onClick={() => onNavigate('game')}
              >
                Update / Retake Game Assessment
              </button>
            </div>
          ) : (
            <div className="cd-module-body">
              <p className="cd-pending-text">
                Play the interactive letter-bubble game and analyze metrics to include visual attention data.
              </p>
              <button
                type="button"
                className="btn-game-trigger cd-card-btn"
                onClick={() => onNavigate('game')}
              >
                Start Game Assessment
              </button>
            </div>
          )}
        </div>

        {/* Handwriting Analysis Card */}
        <div className="cd-module-card">
          <div className="cd-module-header">
            <h4>2. Handwriting Analysis</h4>
            <span className={hasHandwriting ? 'hw-badge hw-badge-typical' : 'hw-badge hw-badge-neutral'}>
              {hasHandwriting ? 'Completed' : 'Pending'}
            </span>
          </div>

          {hasHandwriting ? (
            <div className="cd-module-body">
              <div className="cd-kpi-row">
                <span className="cd-kpi-label">Handwriting Overview</span>
                <strong>{handwritingResult.overall.screening_category}</strong>
              </div>
              <div className="cd-mini-stats">
                <div>
                  <span>Consistency</span>
                  <strong>{handwritingResult.overall.consistency_score}/100</strong>
                </div>
                <div>
                  <span>Reliability</span>
                  <strong>
                    {handwritingResult.reliability.level} ({handwritingResult.reliability.score}%)
                  </strong>
                </div>
                <div>
                  <span>Features Checked</span>
                  <strong>{handwritingResult.features?.length || 7}</strong>
                </div>
              </div>
              <button
                type="button"
                className="btn-secondary-pill cd-card-btn"
                onClick={() => onNavigate('handwriting')}
              >
                View Details / Upload New Sample
              </button>
            </div>
          ) : (
            <div className="cd-module-body">
              <p className="cd-pending-text">
                Upload or snap a handwriting sample to include letter formation, spacing, and alignment checks.
              </p>
              <button
                type="button"
                className="btn-game-trigger cd-card-btn"
                onClick={() => onNavigate('handwriting')}
              >
                Start Handwriting Analysis
              </button>
            </div>
          )}
        </div>
      </div>

      {loading && (
        <div className="hw-alert hw-alert-info">Generating combined screening observations...</div>
      )}
      {error && (
        <div className="hw-alert hw-alert-error">{error}</div>
      )}

      {/* Combined Screening Observations */}
      {combined && (
        <>
          <div className="cd-synthesis-card">
            <div className="cd-synthesis-top">
              <div>
                <span className="hw-eyebrow">Combined Screening Observations</span>
                <h3>{combined.overall.status}</h3>
              </div>
              <span className={badgeClass(combined.overall.badge)}>
                {combined.completed_modules.game && combined.completed_modules.handwriting
                  ? 'Both Modules Combined'
                  : 'Single Module Active'}
              </span>
            </div>
            <p className="cd-synthesis-text">{combined.overall.synthesis}</p>
            <ul className="cd-observations-list">
              {combined.combined_observations.map((obs, idx) => (
                <li key={idx}>{obs}</li>
              ))}
            </ul>
          </div>

          {/* Student-Friendly Report */}
          <div className="cd-report-card">
            <div className="cd-report-header">
              <div>
                <span className="hw-eyebrow">Student-Friendly Report</span>
                <h3>{combined.student_report.headline}</h3>
              </div>
              <button
                type="button"
                className="btn-secondary-pill no-print"
                onClick={() => window.print()}
              >
                Print Report
              </button>
            </div>

            <p className="cd-encouragement">{combined.student_report.encouragement}</p>

            <div className="cd-report-columns">
              <div className="cd-report-block cd-strengths">
                <h4>What Went Well</h4>
                <ul>
                  {combined.student_report.strengths.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>

              <div className="cd-report-block cd-practice">
                <h4>Fun Practice Ideas</h4>
                <ul>
                  {combined.student_report.practice_tips.map((tip, idx) => (
                    <li key={idx}>{tip}</li>
                  ))}
                </ul>
              </div>
            </div>

            {combined.student_report.focus_areas.length > 0 && (
              <div className="cd-focus-block">
                <h4>Areas Worth Supporting</h4>
                <ul>
                  {combined.student_report.focus_areas.map((area, idx) => (
                    <li key={idx}>{area}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="cd-next-steps">
              <strong>Next Steps:</strong> {combined.student_report.next_steps}
            </div>
          </div>

          <div className="hw-disclaimer-box">
            <strong>Important Educational &amp; Medical Disclaimer:</strong> {combined.disclaimer}
          </div>
        </>
      )}
    </div>
  );
}
