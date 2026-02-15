import React from 'react';

/**
 * ExamplePhrases Component
 *
 * Displays clickable example financial phrases for quick testing.
 * Helps users understand the model's capabilities without typing.
 *
 * WHY THIS DESIGN:
 * - Provides immediate value - users can test without writing examples
 * - Shows the diversity of financial language (positive, negative, neutral)
 * - Click-to-populate pattern is intuitive and reduces friction
 */

const ExamplePhrases = ({ onPhraseClick }) => {
  // Example phrases covering different sentiments
  // WHY THESE EXAMPLES: Representative of real financial news/reports
  const examples = [
    {
      text: 'Revenue surged 40% beating all estimates',
      sentiment: 'positive',
      icon: '📈',
    },
    {
      text: 'The company filed for bankruptcy protection',
      sentiment: 'negative',
      icon: '📉',
    },
    {
      text: 'Q3 results were in line with expectations',
      sentiment: 'neutral',
      icon: '📊',
    },
    {
      text: 'Operating margins improved significantly',
      sentiment: 'positive',
      icon: '💹',
    },
    {
      text: 'Massive layoffs announced amid restructuring',
      sentiment: 'negative',
      icon: '⚠️',
    },
    {
      text: 'Dividend maintained at current levels',
      sentiment: 'neutral',
      icon: '💰',
    },
  ];

  /**
   * Get color classes based on expected sentiment
   * WHY: Visual cues help users understand what to expect
   */
  const getColorClasses = (sentiment) => {
    const classes = {
      positive: 'border-green-300 bg-green-50 hover:bg-green-100 hover:border-green-400',
      negative: 'border-red-300 bg-red-50 hover:bg-red-100 hover:border-red-400',
      neutral: 'border-gray-300 bg-gray-50 hover:bg-gray-100 hover:border-gray-400',
    };
    return classes[sentiment] || classes.neutral;
  };

  return (
    <div className="w-full max-w-4xl mx-auto">
      <div className="bg-white rounded-lg shadow-md p-6 animate-fade-in">
        <h3 className="text-lg font-semibold text-gray-800 mb-4 flex items-center">
          <span className="mr-2">💡</span>
          Try These Examples
        </h3>

        <p className="text-sm text-gray-600 mb-4">
          Click any phrase below to analyze its sentiment
        </p>

        {/* Grid of example chips */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {examples.map((example, index) => (
            <button
              key={index}
              onClick={() => onPhraseClick(example.text)}
              className={`
                text-left p-4 rounded-lg border-2 transition-all duration-200
                transform hover:scale-105 active:scale-95 cursor-pointer
                ${getColorClasses(example.sentiment)}
              `}
            >
              <div className="flex items-start">
                <span className="text-2xl mr-3">{example.icon}</span>
                <div className="flex-1">
                  <p className="text-sm font-medium text-gray-800">
                    {example.text}
                  </p>
                  <p className="text-xs text-gray-500 mt-1 capitalize">
                    Expected: {example.sentiment}
                  </p>
                </div>
              </div>
            </button>
          ))}
        </div>

        {/* Additional tip */}
        <div className="mt-4 pt-4 border-t border-gray-200">
          <p className="text-xs text-gray-500 text-center">
            💡 Tip: You can also type your own financial text above
          </p>
        </div>
      </div>
    </div>
  );
};

export default ExamplePhrases;
