import React, { useState, useEffect } from 'react';
import axios from 'axios';

/**
 * SentimentAnalyzer Component
 *
 * Main component for analyzing financial text sentiment.
 * Handles user input, API calls, and result display with confidence visualization.
 *
 * WHY THIS DESIGN:
 * - Single responsibility: handles only the analysis flow
 * - Controlled component pattern for predictable state management
 * - Clear visual feedback for loading, success, and error states
 */

const API_BASE_URL = 'http://localhost:8000';

const SentimentAnalyzer = ({ onExampleClick }) => {
  // State management
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  /**
   * Listen for example phrase events from ExamplePhrases component
   * WHY: Allows clicking examples to populate the text field automatically
   */
  useEffect(() => {
    const handleExamplePhrase = (event) => {
      setText(event.detail);
      setResult(null); // Clear previous results
      setError(null); // Clear any errors
    };

    window.addEventListener('examplePhrase', handleExamplePhrase);

    // Cleanup: remove event listener on unmount
    return () => {
      window.removeEventListener('examplePhrase', handleExamplePhrase);
    };
  }, []);

  /**
   * Handle sentiment analysis
   * WHY ASYNC: API call is asynchronous, prevents UI blocking
   */
  const analyzeSentiment = async () => {
    // Validation: ensure text is not empty
    if (!text.trim()) {
      setError('Please enter some text to analyze');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      // Call FastAPI backend
      const response = await axios.post(`${API_BASE_URL}/predict`, {
        text: text.trim(),
      });

      setResult(response.data);
    } catch (err) {
      // Error handling with user-friendly messages
      if (err.response) {
        // Server responded with error
        setError(`Server error: ${err.response.data.detail || 'Unknown error'}`);
      } else if (err.request) {
        // No response from server
        setError(
          'Cannot connect to backend. Make sure the API is running on http://localhost:8000'
        );
      } else {
        // Other error
        setError(`Error: ${err.message}`);
      }
    } finally {
      setLoading(false);
    }
  };

  /**
   * Handle Enter key press in textarea
   * WHY: Better UX - users expect Enter to submit
   */
  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      analyzeSentiment();
    }
  };

  /**
   * Get color class based on sentiment
   * WHY: Centralized color logic for consistency
   */
  const getSentimentColor = (sentiment) => {
    const colors = {
      positive: 'text-positive',
      negative: 'text-negative',
      neutral: 'text-neutral',
    };
    return colors[sentiment] || 'text-gray-500';
  };

  /**
   * Get background color for sentiment badge
   */
  const getSentimentBgColor = (sentiment) => {
    const colors = {
      positive: 'bg-green-100 border-green-300',
      negative: 'bg-red-100 border-red-300',
      neutral: 'bg-gray-100 border-gray-300',
    };
    return colors[sentiment] || 'bg-gray-100 border-gray-300';
  };

  return (
    <div className="w-full max-w-4xl mx-auto space-y-6">
      {/* Input Section */}
      <div className="bg-white rounded-lg shadow-md p-6 animate-fade-in">
        <label
          htmlFor="text-input"
          className="block text-sm font-semibold text-gray-700 mb-2"
        >
          Enter Financial Text
        </label>
        <textarea
          id="text-input"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="e.g., Revenue increased by 20% YoY, beating analyst expectations..."
          className="w-full h-32 px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-none transition-all duration-200"
          disabled={loading}
        />

        <div className="mt-4 flex items-center justify-between">
          <span className="text-sm text-gray-500">
            {text.length} characters {text.length > 0 && `(~${text.split(' ').length} words)`}
          </span>

          <button
            onClick={analyzeSentiment}
            disabled={loading || !text.trim()}
            className="px-6 py-2.5 bg-blue-600 text-white font-medium rounded-lg hover:bg-blue-700 focus:ring-4 focus:ring-blue-300 disabled:bg-gray-400 disabled:cursor-not-allowed transition-all duration-200 transform hover:scale-105 active:scale-95"
          >
            {loading ? (
              <span className="flex items-center">
                <svg
                  className="animate-spin -ml-1 mr-3 h-5 w-5 text-white"
                  xmlns="http://www.w3.org/2000/svg"
                  fill="none"
                  viewBox="0 0 24 24"
                >
                  <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                  ></circle>
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                  ></path>
                </svg>
                Analyzing...
              </span>
            ) : (
              'Analyze Sentiment'
            )}
          </button>
        </div>
      </div>

      {/* Error Message */}
      {error && (
        <div className="bg-red-50 border-l-4 border-red-500 p-4 rounded-lg animate-slide-up">
          <div className="flex">
            <div className="flex-shrink-0">
              <svg
                className="h-5 w-5 text-red-500"
                viewBox="0 0 20 20"
                fill="currentColor"
              >
                <path
                  fillRule="evenodd"
                  d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
                  clipRule="evenodd"
                />
              </svg>
            </div>
            <div className="ml-3">
              <p className="text-sm text-red-700">{error}</p>
            </div>
          </div>
        </div>
      )}

      {/* Result Section */}
      {result && (
        <div className="bg-white rounded-lg shadow-md p-6 space-y-4 animate-slide-up">
          {/* Mock Mode Warning */}
          {result.mock_mode && (
            <div className="bg-yellow-50 border-l-4 border-yellow-400 p-4 rounded">
              <p className="text-sm text-yellow-800">
                <strong>Mock Mode:</strong> Using simulated predictions. Train the model
                for real results.
              </p>
            </div>
          )}

          {/* Sentiment Badge */}
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-gray-800">Result</h3>
            <span
              className={`px-4 py-2 rounded-full border-2 font-bold text-lg capitalize ${getSentimentBgColor(
                result.sentiment
              )} ${getSentimentColor(result.sentiment)}`}
            >
              {result.sentiment}
            </span>
          </div>

          {/* Original Text */}
          <div>
            <p className="text-sm text-gray-600 mb-1">Analyzed Text:</p>
            <p className="text-gray-800 italic bg-gray-50 p-3 rounded border border-gray-200">
              "{result.text}"
            </p>
          </div>

          {/* Confidence Scores */}
          <div>
            <p className="text-sm font-semibold text-gray-700 mb-3">
              Confidence Scores
            </p>
            <div className="space-y-3">
              {/* Positive */}
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-sm font-medium text-green-700">Positive</span>
                  <span className="text-sm font-medium text-green-700">
                    {(result.confidence_scores.positive * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                  <div
                    className="bg-green-500 h-3 rounded-full transition-all duration-500 ease-out"
                    style={{ width: `${result.confidence_scores.positive * 100}%` }}
                  ></div>
                </div>
              </div>

              {/* Neutral */}
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-sm font-medium text-gray-700">Neutral</span>
                  <span className="text-sm font-medium text-gray-700">
                    {(result.confidence_scores.neutral * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                  <div
                    className="bg-gray-500 h-3 rounded-full transition-all duration-500 ease-out"
                    style={{ width: `${result.confidence_scores.neutral * 100}%` }}
                  ></div>
                </div>
              </div>

              {/* Negative */}
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-sm font-medium text-red-700">Negative</span>
                  <span className="text-sm font-medium text-red-700">
                    {(result.confidence_scores.negative * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                  <div
                    className="bg-red-500 h-3 rounded-full transition-all duration-500 ease-out"
                    style={{ width: `${result.confidence_scores.negative * 100}%` }}
                  ></div>
                </div>
              </div>
            </div>
          </div>

          {/* Model Info */}
          <div className="pt-3 border-t border-gray-200">
            <p className="text-xs text-gray-500">
              Model: <span className="font-medium">{result.model}</span>
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default SentimentAnalyzer;
