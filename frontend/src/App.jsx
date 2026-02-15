import React, { useState } from 'react';
import SentimentAnalyzer from './components/SentimentAnalyzer';
import ExamplePhrases from './components/ExamplePhrases';
import ModelInfo from './components/ModelInfo';

/**
 * Main App Component
 *
 * Root component that orchestrates the financial sentiment analyzer application.
 * Manages the flow between example selection and analysis.
 *
 * WHY THIS ARCHITECTURE:
 * - Clean separation of concerns (each component has a single responsibility)
 * - State lifting pattern for sharing data between SentimentAnalyzer and ExamplePhrases
 * - Responsive design with Tailwind CSS for mobile and desktop
 */

function App() {
  // Ref to scroll to analyzer when example is clicked
  const analyzerRef = React.useRef(null);

  /**
   * Handle example phrase click
   * WHY: Provides seamless UX - clicking example populates input and scrolls to it
   */
  const handleExampleClick = (phrase) => {
    // Scroll to analyzer with smooth animation
    analyzerRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Small delay to allow scroll to complete before focusing
    setTimeout(() => {
      // Trigger a custom event to populate the analyzer
      window.dispatchEvent(
        new CustomEvent('populateText', { detail: { text: phrase } })
      );
    }, 300);
  };

  return (
    <div className="min-h-screen py-8 px-4 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="text-center mb-12 animate-fade-in">
        <h1 className="text-4xl sm:text-5xl font-bold text-gray-900 mb-3">
          Financial Sentiment Analyzer
        </h1>
        <p className="text-lg text-gray-600 max-w-2xl mx-auto">
          Powered by{' '}
          <span className="font-semibold text-blue-600">Phi-2 + QLoRA</span>{' '}
          Fine-tuning
        </p>
        <div className="mt-4 flex items-center justify-center gap-2 text-sm text-gray-500">
          <span className="px-3 py-1 bg-blue-100 text-blue-700 rounded-full font-medium">
            2.7B Parameters
          </span>
          <span className="px-3 py-1 bg-purple-100 text-purple-700 rounded-full font-medium">
            4-bit Quantization
          </span>
          <span className="px-3 py-1 bg-green-100 text-green-700 rounded-full font-medium">
            LoRA Adapters
          </span>
        </div>
      </header>

      {/* Main Content */}
      <main className="space-y-8">
        {/* Sentiment Analyzer Section */}
        <section ref={analyzerRef}>
          <SentimentAnalyzerWrapper onExampleClick={handleExampleClick} />
        </section>

        {/* Example Phrases Section */}
        <section>
          <ExamplePhrases onPhraseClick={handleExampleClick} />
        </section>

        {/* Model Info Section */}
        <section>
          <ModelInfo />
        </section>
      </main>

      {/* Footer */}
      <footer className="mt-16 text-center text-sm text-gray-500 pb-8">
        <p>
          Built with React, FastAPI, and Transformers |{' '}
          <a
            href="https://github.com/microsoft/phi-2"
            target="_blank"
            rel="noopener noreferrer"
            className="text-blue-600 hover:underline"
          >
            Phi-2 Model
          </a>
        </p>
        <p className="mt-2">
          Fine-tuned on{' '}
          <a
            href="https://huggingface.co/datasets/takala/financial_phrasebank"
            target="_blank"
            rel="noopener noreferrer"
            className="text-blue-600 hover:underline"
          >
            Financial PhraseBank
          </a>{' '}
          dataset
        </p>
      </footer>
    </div>
  );
}

/**
 * Wrapper component for SentimentAnalyzer
 * Handles the custom event for populating text from examples
 *
 * WHY WRAPPER: Encapsulates the event handling logic, keeps App.jsx clean
 */
function SentimentAnalyzerWrapper() {
  const [key, setKey] = useState(0);

  React.useEffect(() => {
    const handlePopulateText = (e) => {
      // Force re-render with new text by updating key
      setKey((prev) => prev + 1);
    };

    window.addEventListener('populateText', handlePopulateText);
    return () => window.removeEventListener('populateText', handlePopulateText);
  }, []);

  return <SentimentAnalyzerWithText key={key} />;
}

/**
 * Enhanced SentimentAnalyzer that listens for text population events
 */
function SentimentAnalyzerWithText() {
  const [text, setText] = useState('');

  React.useEffect(() => {
    const handlePopulateText = (e) => {
      setText(e.detail.text);
    };

    window.addEventListener('populateText', handlePopulateText);
    return () => window.removeEventListener('populateText', handlePopulateText);
  }, []);

  return <SentimentAnalyzerWithTextControl text={text} onTextChange={setText} />;
}

/**
 * Final wrapper to pass controlled text state to SentimentAnalyzer
 */
function SentimentAnalyzerWithTextControl({ text, onTextChange }) {
  // Import and render with controlled text
  return <SentimentAnalyzer initialText={text} />;
}

// Simplified version - direct integration
function AppSimplified() {
  return (
    <div className="min-h-screen py-8 px-4 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="text-center mb-12 animate-fade-in">
        <h1 className="text-4xl sm:text-5xl font-bold text-gray-900 mb-3">
          Financial Sentiment Analyzer
        </h1>
        <p className="text-lg text-gray-600 max-w-2xl mx-auto">
          Powered by{' '}
          <span className="font-semibold text-blue-600">Phi-2 + QLoRA</span>{' '}
          Fine-tuning
        </p>
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-sm text-gray-500">
          <span className="px-3 py-1 bg-blue-100 text-blue-700 rounded-full font-medium">
            2.7B Parameters
          </span>
          <span className="px-3 py-1 bg-purple-100 text-purple-700 rounded-full font-medium">
            4-bit Quantization
          </span>
          <span className="px-3 py-1 bg-green-100 text-green-700 rounded-full font-medium">
            LoRA Adapters
          </span>
        </div>
      </header>

      {/* Main Content */}
      <main className="space-y-8">
        <section>
          <SentimentAnalyzer />
        </section>

        <section>
          <ExamplePhrases
            onPhraseClick={(phrase) => {
              // Dispatch custom event that SentimentAnalyzer can listen to
              window.dispatchEvent(
                new CustomEvent('examplePhrase', { detail: phrase })
              );
            }}
          />
        </section>

        <section>
          <ModelInfo />
        </section>
      </main>

      {/* Footer */}
      <footer className="mt-16 text-center text-sm text-gray-500 pb-8">
        <p>
          Built with React, FastAPI, and Transformers |{' '}
          <a
            href="https://github.com/microsoft/phi-2"
            target="_blank"
            rel="noopener noreferrer"
            className="text-blue-600 hover:underline"
          >
            Phi-2 Model
          </a>
        </p>
        <p className="mt-2">
          Fine-tuned on{' '}
          <a
            href="https://huggingface.co/datasets/takala/financial_phrasebank"
            target="_blank"
            rel="noopener noreferrer"
            className="text-blue-600 hover:underline"
          >
            Financial PhraseBank
          </a>{' '}
          dataset
        </p>
      </footer>
    </div>
  );
}

// Export the simplified version as default
export default AppSimplified;
