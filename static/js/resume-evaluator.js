// Resume Evaluator with Recruiter Handbook Support
document.addEventListener('DOMContentLoaded', function() {
    const evaluationForm = document.getElementById('evaluationForm');
    const feedbackForm = document.getElementById('feedbackForm');
    const resultDiv = document.getElementById('evaluation-result');
    const submitBtn = document.getElementById('submitBtn');
    let currentRating = 0;
    let currentHandbookContent = ''; // Store current handbook content for PDF generation
    
    // Load JobID suggestions on page load
    loadJobIdSuggestions();

    // Star rating functionality
    const starRating = document.getElementById('star-rating');
    const stars = starRating.querySelectorAll('.star');
    const ratingInput = document.getElementById('rating');

    stars.forEach(star => {
        star.addEventListener('mouseover', function() {
            const value = parseInt(this.dataset.value);
            stars.forEach(s => {
                if (parseInt(s.dataset.value) <= value) {
                    s.classList.add('selected');
                } else {
                    s.classList.remove('selected');
                }
            });
        });
    });

    starRating.addEventListener('mouseout', function() {
        stars.forEach(star => {
            if (parseInt(star.dataset.value) <= currentRating) {
                star.classList.add('selected');
            } else {
                star.classList.remove('selected');
            }
        });
    });

    stars.forEach(star => {
        star.addEventListener('click', function() {
            currentRating = parseInt(this.dataset.value);
            ratingInput.value = currentRating;
            stars.forEach(s => {
                if (parseInt(s.dataset.value) <= currentRating) {
                    s.classList.add('selected');
                } else {
                    s.classList.remove('selected');
                }
            });
        });
    });

    // Evaluation form submission with streaming support
    evaluationForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Evaluating...';

        const formData = new FormData(evaluationForm);

        try {
            const response = await fetch('/evaluate-stream', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let dataStore = {}; // Store all data from streaming

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop(); // Keep incomplete line in buffer

                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        try {
                            const eventData = JSON.parse(line.slice(6));
                            
                            if (eventData.status === 'basic_results') {
                                // Store and display basic results
                                dataStore = { ...dataStore, ...eventData };
                                displayBasicResults(dataStore);
                                
                            } else if (eventData.status === 'additional_data') {
                                // Store and display job stability and career progression
                                dataStore.job_stability = eventData.job_stability;
                                dataStore.career_progression = eventData.career_progression;
                                displayAdditionalData(dataStore);
                                
                            } else if (eventData.status === 'questions') {
                                // Store and display interview questions
                                dataStore.technical_questions = eventData.technical_questions;
                                dataStore.nontechnical_questions = eventData.nontechnical_questions;
                                dataStore.behavioral_questions = eventData.behavioral_questions;
                                displayQuestions(dataStore);
                                
                            } else if (eventData.status === 'complete') {
                                console.log('Evaluation complete!');
                                
                            } else if (eventData.status === 'error') {
                                throw new Error(eventData.message);
                            }
                        } catch (parseError) {
                            console.error('Error parsing SSE data:', parseError);
                        }
                    }
                }
            }
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while evaluating the resume: ' + error.message);
        } finally {
            submitBtn.disabled = false;
            submitBtn.innerHTML = 'Evaluate Resume';
        }
    });

    function displayBasicResults(data) {
        resultDiv.style.display = 'block';
        
        // Scroll to results
        setTimeout(() => {
            resultDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);

        // Match Score
        document.getElementById('progress-bar').style.width = data.match_percentage + '%';
        document.getElementById('progress-bar').textContent = data.match_percentage_str || data.match_percentage + '%';
        document.getElementById('match-score').textContent = data.match_percentage_str || data.match_percentage + '%';

        // Match Factors
        const factors = data.match_factors || {};
        updateMatchFactor('skills-match', factors['Skills Match'] || 0);
        updateMatchFactor('experience-match', factors['Experience Match'] || 0);
        updateMatchFactor('education-match', factors['Education Match'] || 0);
        updateMatchFactor('industry-match', factors['Industry Knowledge'] || 0);
        updateMatchFactor('certification-match', factors['Certification Match'] || 0);

        // Profile Summary
        document.getElementById('profile-summary').textContent = data.profile_summary || 'No summary available';
        document.getElementById('missing-keywords').innerHTML = (data.missing_keywords && data.missing_keywords.length > 0)
            ? data.missing_keywords.map(kw => `<span class="badge bg-warning text-dark">${kw}</span>`).join('')
            : '<span class="text-success">No missing keywords</span>';
        document.getElementById('extra-info').textContent = data.extra_info || 'No additional information provided.';

        // Set evaluation ID for feedback
        document.getElementById('evaluation-id').value = data.id;
    }

    function updateMatchFactor(id, value) {
        const element = document.getElementById(id);
        const scoreElement = document.getElementById(id + '-score');
        if (element && scoreElement) {
            element.style.width = value + '%';
            scoreElement.textContent = value + '%';
        }
    }

    function displayAdditionalData(data) {
        // Job Stability
        if (data.job_stability) {
            const stability = data.job_stability;
            document.getElementById('stability-score-bar').style.width = stability.StabilityScore + '%';
            document.getElementById('stability-score').textContent = stability.StabilityScore;
            document.getElementById('risk-level').textContent = stability.RiskLevel;
            document.getElementById('risk-level').className = 'badge bg-' +
                (stability.RiskLevel === 'Low' ? 'success' : stability.RiskLevel === 'Medium' ? 'warning' : 'danger');
            document.getElementById('average-tenure').textContent = stability.AverageJobTenure;
            document.getElementById('job-count').textContent = stability.JobCount;
            document.getElementById('stability-explanation').textContent = stability.ReasoningExplanation;
        }

        // Career Progression
        if (data.career_progression) {
            const progression = data.career_progression;
            document.getElementById('progression-score-bar').style.width = progression.progression_score + '%';
            document.getElementById('progression-score-bar').textContent = progression.progression_score + '%';
            document.getElementById('progression-score').textContent = progression.progression_score;

            // Key Observations
            const observationsList = document.getElementById('key-observations');
            observationsList.innerHTML = (progression.key_observations || []).map(obs =>
                `<li class="list-group-item">${obs}</li>`
            ).join('');

            // Career Path
            const careerPathBody = document.getElementById('career-path-body');
            careerPathBody.innerHTML = (progression.career_path || []).map(job => `
                <tr>
                    <td>${job.title}</td>
                    <td>${job.company}</td>
                    <td>${job.duration}</td>
                    <td><span class="badge bg-${getLevelColor(job.level)}">${job.level}</span></td>
                    <td><span class="badge bg-${getProgressionColor(job.progression)}">${job.progression}</span></td>
                </tr>
            `).join('');

            // Red Flags
            const redFlagsDiv = document.getElementById('red-flags');
            redFlagsDiv.innerHTML = (progression.red_flags && progression.red_flags.length > 0)
                ? progression.red_flags.map(flag => `<div>⚠️ ${flag}</div>`).join('')
                : '<div class="text-success">No significant red flags detected</div>';

            // Reasoning
            document.getElementById('progression-reasoning').textContent = progression.reasoning;
        }
    }

    function displayQuestions(data) {
        // Quick Checks
        const quickChecksList = document.getElementById('quick-checks-questions');
        quickChecksList.innerHTML = (data.behavioral_questions || []).map(q =>
            `<li class="list-group-item">${q}</li>`
        ).join('');

        // Soft Skills
        const softSkillsList = document.getElementById('soft-skills-questions');
        softSkillsList.innerHTML = (data.nontechnical_questions || []).map(q =>
            `<li class="list-group-item">${q}</li>`
        ).join('');

        // Technical Skills
        const techSkillsList = document.getElementById('technical-skills-questions');
        techSkillsList.innerHTML = (data.technical_questions || []).map(q =>
            `<li class="list-group-item">${q}</li>`
        ).join('');
    }

    // Feedback form submission
    feedbackForm.addEventListener('submit', function(e) {
        e.preventDefault();
        if (currentRating === 0) {
            alert('Please select a rating before submitting feedback.');
            return;
        }

        const formData = new FormData(feedbackForm);
        const feedbackData = {
            evaluation_id: formData.get('evaluation_id'),
            rating: formData.get('rating'),
            comments: formData.get('comments')
        };

        fetch('/api/feedback', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(feedbackData)
        })
        .then(response => response.json())
        .then(data => {
            if (data.error) {
                alert('Error: ' + data.error);
            } else {
                alert('Feedback submitted successfully!');
                feedbackForm.reset();
                currentRating = 0;
                stars.forEach(star => star.classList.remove('selected'));
            }
        })
        .catch(error => {
            console.error('Error:', error);
            alert('An error occurred while submitting feedback.');
        });
    });

    // Standalone Recruiter Handbook Generation
    const handbookForm = document.getElementById('handbookGenerationForm');
    const generateHandbookBtn = document.getElementById('generateHandbookBtn');
    const downloadHandbookPDFBtn = document.getElementById('downloadHandbookPDF');
    const resetHandbookBtn = document.getElementById('resetHandbookForm');

    if (handbookForm) {
        handbookForm.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const jobDescription = document.getElementById('handbook_job_description').value;
            const additionalContext = document.getElementById('handbook_additional_context').value;

            if (!jobDescription.trim()) {
                alert('Please provide a job description.');
                return;
            }

            // Show loading state
            document.getElementById('handbook-input-section').style.display = 'none';
            document.getElementById('handbook-loading').style.display = 'block';
            document.getElementById('handbook-result-section').style.display = 'none';
            document.getElementById('handbook-error').style.display = 'none';

            generateHandbookBtn.disabled = true;

            try {
                const jobId = document.getElementById('handbook_oorwin_job_id').value.trim();
                
                const response = await fetch('/api/generate-recruiter-handbook', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        job_description: jobDescription,
                        additional_context: additionalContext,
                        oorwin_job_id: jobId
                    })
                });

                const data = await response.json();

                if (response.ok && data.success) {
                    // Store content for PDF generation
                    currentHandbookContent = data.markdown_content;

                    // Render markdown content
                    const htmlContent = marked.parse(data.markdown_content);
                    const cleanHTML = DOMPurify.sanitize(htmlContent);
                    
                    document.getElementById('handbook-content').innerHTML = cleanHTML;
                    
                    // Show result section
                    document.getElementById('handbook-loading').style.display = 'none';
                    document.getElementById('handbook-result-section').style.display = 'block';
                    
                    // Scroll to results
                    document.getElementById('handbook-result-section').scrollIntoView({ 
                        behavior: 'smooth', 
                        block: 'start' 
                    });
                } else {
                    throw new Error(data.message || 'Failed to generate handbook');
                }
            } catch (error) {
                console.error('Error:', error);
                document.getElementById('handbook-loading').style.display = 'none';
                document.getElementById('handbook-error').style.display = 'block';
                document.getElementById('handbook-error-message').textContent = error.message;
                document.getElementById('handbook-input-section').style.display = 'block';
            } finally {
                generateHandbookBtn.disabled = false;
            }
        });
    }

    // Download PDF button
    if (downloadHandbookPDFBtn) {
        downloadHandbookPDFBtn.addEventListener('click', async function() {
            if (!currentHandbookContent) {
                alert('No handbook content to download.');
                return;
            }

            downloadHandbookPDFBtn.disabled = true;
            downloadHandbookPDFBtn.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Generating PDF...';

            try {
                const response = await fetch('/api/download-handbook-pdf', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        markdown_content: currentHandbookContent
                    })
                });

                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.style.display = 'none';
                    a.href = url;
                    a.download = `Recruiter_Handbook_${new Date().getTime()}.pdf`;
                    document.body.appendChild(a);
                    a.click();
                    window.URL.revokeObjectURL(url);
                    document.body.removeChild(a);
                } else {
                    const data = await response.json();
                    throw new Error(data.message || 'Failed to generate PDF');
                }
            } catch (error) {
                console.error('Error:', error);
                alert('Failed to download PDF: ' + error.message);
            } finally {
                downloadHandbookPDFBtn.disabled = false;
                downloadHandbookPDFBtn.innerHTML = '<i class="bi bi-download"></i> Download PDF';
            }
        });
    }

    // Reset button to generate new handbook
    if (resetHandbookBtn) {
        resetHandbookBtn.addEventListener('click', function() {
            document.getElementById('handbook-result-section').style.display = 'none';
            document.getElementById('handbook-input-section').style.display = 'block';
            document.getElementById('handbook-error').style.display = 'none';
            currentHandbookContent = '';
            handbookForm.reset();
        });
    }
    
    // Auto-fill job description when JobID is entered in handbook form
    const handbookJobIdInput = document.getElementById('handbook_oorwin_job_id');
    if (handbookJobIdInput) {
        handbookJobIdInput.addEventListener('blur', async function() {
            const jobId = this.value.trim();
            if (jobId) {
                await autoFillJobDescription(jobId);
            }
        });
    }
});

// Helper functions
function getLevelColor(level) {
    const colors = {
        'Entry': 'secondary',
        'Mid': 'info',
        'Senior': 'primary',
        'Lead': 'success',
        'Manager': 'warning'
    };
    return colors[level] || 'secondary';
}

function getProgressionColor(progression) {
    const colors = {
        'Promotion': 'success',
        'Lateral': 'warning',
        'Step Back': 'danger'
    };
    return colors[progression] || 'secondary';
}

// Load JobID suggestions for auto-suggest
async function loadJobIdSuggestions() {
    try {
        const response = await fetch('/api/get-job-ids');
        const data = await response.json();
        
        if (data.success && data.job_ids) {
            // Populate datalist for Match Maker form
            const jobIdDatalist = document.getElementById('jobIdSuggestions');
            if (jobIdDatalist) {
                jobIdDatalist.innerHTML = data.job_ids.map(id => 
                    `<option value="${id}">`
                ).join('');
            }
            
            // Populate datalist for Handbook form
            const handbookJobIdDatalist = document.getElementById('handbookJobIdSuggestions');
            if (handbookJobIdDatalist) {
                handbookJobIdDatalist.innerHTML = data.job_ids.map(id => 
                    `<option value="${id}">`
                ).join('');
            }
        }
    } catch (error) {
        console.error('Error loading JobID suggestions:', error);
    }
}

// Auto-fill job description based on JobID
async function autoFillJobDescription(jobId) {
    try {
        const response = await fetch(`/api/get-job-data/${encodeURIComponent(jobId)}`);
        const data = await response.json();
        
        if (data.success) {
            const jobDescTextarea = document.getElementById('handbook_job_description');
            if (jobDescTextarea && !jobDescTextarea.value.trim()) {
                // Only auto-fill if the field is empty
                jobDescTextarea.value = data.job_description;
                
                // Show a small notification
                const notification = document.createElement('small');
                notification.className = 'text-success';
                notification.textContent = `✓ Auto-filled from ${data.source}`;
                jobDescTextarea.parentElement.appendChild(notification);
                
                setTimeout(() => notification.remove(), 3000);
            }
        }
    } catch (error) {
        console.error('Error auto-filling job description:', error);
    }
}

