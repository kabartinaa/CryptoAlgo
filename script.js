// script.js
// Configuration: Corrected port to 5000 to match the Flask backend
const API_URL = 'http://localhost:5000/api/analyze_crypto';

/**
 * Validates the JSON input, sends it to the Flask API, and displays the results.
 */
function analyzeData() {
    const jsonInput = document.getElementById('json-input').value;
    const statusMessage = document.getElementById('status-message');
    const resultsDisplay = document.getElementById('results-display');
    
    // 1. Clear previous output
    resultsDisplay.innerHTML = '';
    statusMessage.textContent = 'Processing...';
    statusMessage.className = '';

    let parsedData;
    try {
        parsedData = JSON.parse(jsonInput);
        if (typeof parsedData !== 'object' || parsedData === null) {
            throw new Error('Input is not a valid JSON object.');
        }
    } catch (e) {
        statusMessage.textContent = `Input Error: ${e.message}`;
        statusMessage.className = 'error';
        return;
    }

    // 2. Send data to the Flask API
    fetch(API_URL, {
        method: 'POST',
        headers: {
            // Important for sending JSON data
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(parsedData),
    })
    .then(response => {
        // Handle HTTP errors (e.g., 400, 500)
        if (!response.ok) {
            // Attempt to read the error message from the JSON body
            return response.json().then(errorData => {
                throw new Error(`Server Error (${response.status}): ${errorData.error || response.statusText}`);
            });
        }
        return response.json();
    })
    .then(data => {
        // 3. Process and display successful results
        statusMessage.textContent = 'Analysis Complete!';
        statusMessage.className = 'success';
        displayResults(data);
    })
    .catch(error => {
        // 4. Handle network or parsing errors
        statusMessage.textContent = `FATAL Error: ${error.message}. Check if the Flask API is running at ${API_URL}`;
        statusMessage.className = 'error';
        console.error('Fetch error:', error);
    });
}

/**
 * Renders the structured data returned by the API onto the webpage.
 * @param {object} data - The JSON response from the API.
 */
function displayResults(data) {
    const resultsDisplay = document.getElementById('results-display');
    resultsDisplay.innerHTML = ''; // Clear previous content

    // --- 1. Final Consensus ---
    const consensusHtml = `
        <div class="consensus">
            <h2>🎯 Final Consensus</h2>
            <p><strong>Algorithm:</strong> ${data.Final_Classification.Algorithm}</p>
            <p><strong>Confidence:</strong> Voted by ${data.Final_Classification.Confidence_Voters} out of 3 classification models.</p>
            <p><strong>Implementation Type (OC-SVM):</strong> ${data.Final_Classification.Type_OCSVM}</p>
        </div>
    `;

    // --- 2. Model Breakdown ---
    const modelBreakdownHtml = `
        <h3>Model Breakdown</h3>
        <div class="prediction-box">
            <strong>GNN (Graph) Prediction:</strong> ${data.Model_Predictions.GNN_Prediction}
        </div>
        <div class="prediction-box">
            <strong>LSTM (Opcode) Prediction:</strong> ${data.Model_Predictions.LSTM_Prediction}
        </div>
        <div class="prediction-box">
            <strong>XGBoost (Structural) Prediction:</strong> ${data.Model_Predictions.XGBoost_Prediction}
        </div>
    `;

    // --- 3. Feature Insights ---
    const insightsHtml = `
        <h3>Feature Insights</h3>
        <p><strong>Protocol Hint:</strong> ${data.Feature_Insights.Protocol_Hint}</p>
        <p><strong>Functions Detected:</strong> ${Array.isArray(data.Feature_Insights.Functions_Detected) ? data.Feature_Insights.Functions_Detected.join(', ') : data.Feature_Insights.Functions_Detected}</p>
    `;

    // --- 4. Detailed Trace (Optional, for transparency/debugging) ---
    // Note: The trace object structure must be correct for JSON.stringify to work.
    const traceHtml = `
        <h3>Detailed Trace</h3>
        <pre>${JSON.stringify(data.Detailed_Trace, null, 2)}</pre>
    `;

    resultsDisplay.innerHTML = consensusHtml + modelBreakdownHtml + insightsHtml + traceHtml;
}