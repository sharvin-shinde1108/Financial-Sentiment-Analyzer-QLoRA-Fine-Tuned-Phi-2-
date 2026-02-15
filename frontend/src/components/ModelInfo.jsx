import React, { useState, useEffect } from 'react';
import axios from 'axios';

/**
 * ModelInfo Component
 *
 * Displays technical information about the fine-tuned model.
 * Fetches data from the backend /model-info endpoint.
 *
 * WHY THIS COMPONENT:
 * - Shows transparency - users know what model is being used
 * - Educational value - explains QLoRA, dataset, and training details
 * - Portfolio value - demonstrates API integration and data presentation
 */

const API_BASE_URL = 'http://localhost:8000';

const ModelInfo = () => {
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  /**
   * Fetch model info on component mount
   * WHY useEffect: Runs once when component mounts, avoids repeated fetches
   */
  useEffect(() => {
    const fetchModelInfo = async () => {
      try {
        const response = await axios.get(`${API_BASE_URL}/model-info`);
        setModelInfo(response.data);
      } catch (err) {
        setError('Failed to load model information');
        console.error(err);
      } finally {
        setLoading(false);
      }
    };

    fetchModelInfo();
  }, []); // Empty dependency array = run once on mount

  if (loading) {
    return (
      <div className="w-full max-w-4xl mx-auto">
        <div className="bg-white rounded-lg shadow-md p-6 animate-fade-in">
          <div className="animate-pulse space-y-4">
            <div className="h-4 bg-gray-200 rounded w-1/4"></div>
            <div className="space-y-2">
              <div className="h-3 bg-gray-200 rounded"></div>
              <div className="h-3 bg-gray-200 rounded w-5/6"></div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (error || !modelInfo) {
    return (
      <div className="w-full max-w-4xl mx-auto">
        <div className="bg-yellow-50 border-l-4 border-yellow-400 p-4 rounded-lg">
          <p className="text-sm text-yellow-800">
            {error || 'Model information unavailable'}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="w-full max-w-4xl mx-auto">
      <div className="bg-gradient-to-br from-blue-50 to-indigo-50 rounded-lg shadow-md p-6 border border-blue-200 animate-fade-in">
        {/* Header */}
        <div className="flex items-center justify-between mb-6">
          <h3 className="text-lg font-bold text-gray-800 flex items-center">
            <span className="text-2xl mr-2">🤖</span>
            Model Information
          </h3>
          <span
            className={`px-3 py-1 rounded-full text-xs font-semibold ${
              modelInfo.mock_mode
                ? 'bg-yellow-200 text-yellow-800'
                : 'bg-green-200 text-green-800'
            }`}
          >
            {modelInfo.mock_mode ? '⚠️ Mock Mode' : '✓ Model Loaded'}
          </span>
        </div>

        {/* Info Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Base Model */}
          <div className="bg-white rounded-lg p-4 shadow-sm">
            <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">
              Base Model
            </p>
            <p className="text-sm font-medium text-gray-800">
              {modelInfo.base_model}
            </p>
            <p className="text-xs text-gray-600 mt-1">
              {modelInfo.parameters}
            </p>
          </div>

          {/* Method */}
          <div className="bg-white rounded-lg p-4 shadow-sm">
            <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">
              Fine-tuning Method
            </p>
            <p className="text-sm font-medium text-gray-800">
              {modelInfo.method}
            </p>
            <p className="text-xs text-gray-600 mt-1">
              Rank: {modelInfo.lora_rank}, Alpha: {modelInfo.lora_alpha}
            </p>
          </div>

          {/* Dataset */}
          <div className="bg-white rounded-lg p-4 shadow-sm">
            <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">
              Training Dataset
            </p>
            <p className="text-sm font-medium text-gray-800">{modelInfo.dataset}</p>
            <p className="text-xs text-gray-600 mt-1">
              3-class sentiment classification
            </p>
          </div>

          {/* Performance */}
          <div className="bg-white rounded-lg p-4 shadow-sm">
            <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">
              Training Accuracy
            </p>
            <p className="text-2xl font-bold text-blue-600">
              {(modelInfo.training_accuracy * 100).toFixed(1)}%
            </p>
            <p className="text-xs text-gray-600 mt-1">On test set</p>
          </div>
        </div>

        {/* What is QLoRA? */}
        <div className="mt-6 pt-6 border-t border-blue-200">
          <details className="group">
            <summary className="cursor-pointer text-sm font-semibold text-gray-700 hover:text-blue-600 transition-colors list-none flex items-center justify-between">
              <span>❓ What is QLoRA?</span>
              <span className="text-gray-400 group-open:rotate-180 transition-transform">
                ▼
              </span>
            </summary>
            <div className="mt-3 text-sm text-gray-600 space-y-2 bg-white/50 p-4 rounded-lg">
              <p>
                <strong>QLoRA</strong> (Quantized Low-Rank Adaptation) combines two
                powerful techniques:
              </p>
              <ul className="list-disc list-inside space-y-1 ml-2">
                <li>
                  <strong>4-bit Quantization:</strong> Reduces model size by 75% (from
                  ~10GB to ~2.5GB) while maintaining quality
                </li>
                <li>
                  <strong>LoRA Adapters:</strong> Instead of fine-tuning all 2.7B
                  parameters, we train only ~0.5M new parameters (adapters)
                </li>
              </ul>
              <p className="pt-2">
                <strong>Why it matters:</strong> QLoRA makes it possible to fine-tune
                large language models on consumer GPUs (Google Colab, Kaggle) in under
                an hour, achieving near-identical performance to full fine-tuning.
              </p>
            </div>
          </details>
        </div>

        {/* Footer note */}
        {modelInfo.mock_mode && (
          <div className="mt-4 bg-yellow-100 border border-yellow-300 rounded-lg p-3">
            <p className="text-xs text-yellow-800">
              <strong>Note:</strong> Currently using simulated predictions. Run the
              training script in <code className="bg-yellow-200 px-1 rounded">training/train.py</code> to enable the real fine-tuned model.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};

export default ModelInfo;
