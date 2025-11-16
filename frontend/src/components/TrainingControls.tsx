import React, { useState } from 'react';

interface TrainingControlsProps {
  onStartTraining: (config: TrainingConfig) => void;
  isTraining: boolean;
  progress?: number;
}

interface TrainingConfig {
  modelType: 'unet' | 'deeplabv3' | 'segnet';
  batchSize: number;
  learningRate: number;
  epochs: number;
  augmentation: boolean;
  validationSplit: number;
}

const defaultConfig: TrainingConfig = {
  modelType: 'unet',
  batchSize: 8,
  learningRate: 0.001,
  epochs: 50,
  augmentation: true,
  validationSplit: 0.2,
};

export const TrainingControls: React.FC<TrainingControlsProps> = ({
  onStartTraining,
  isTraining,
  progress = 0
}) => {
  const [config, setConfig] = useState<TrainingConfig>(defaultConfig);
  const [isExpanded, setIsExpanded] = useState(false);

  const handleConfigChange = (key: keyof TrainingConfig, value: any) => {
    setConfig(prev => ({ ...prev, [key]: value }));
  };

  const handleStartTraining = () => {
    if (!isTraining) {
      onStartTraining(config);
    }
  };

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold text-gray-900">Model Training</h3>
        <button
          onClick={() => setIsExpanded(!isExpanded)}
          className="text-sm text-blue-600 hover:text-blue-800"
        >
          {isExpanded ? 'Hide Settings' : 'Show Settings'}
        </button>
      </div>

      {isExpanded && (
        <div className="space-y-4 mb-6">
          {/* Model Type */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Model Architecture
            </label>
            <select
              value={config.modelType}
              onChange={(e) => handleConfigChange('modelType', e.target.value)}
              className="w-full rounded-md border-gray-300 shadow-sm focus:border-blue-500 focus:ring-blue-500"
              disabled={isTraining}
            >
              <option value="unet">U-Net</option>
              <option value="deeplabv3">DeepLab V3+</option>
              <option value="segnet">SegNet</option>
            </select>
          </div>

          {/* Training Parameters */}
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Batch Size
              </label>
              <input
                type="number"
                value={config.batchSize}
                onChange={(e) => handleConfigChange('batchSize', parseInt(e.target.value))}
                min="1"
                max="32"
                className="w-full rounded-md border-gray-300 shadow-sm focus:border-blue-500 focus:ring-blue-500"
                disabled={isTraining}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Learning Rate
              </label>
              <input
                type="number"
                value={config.learningRate}
                onChange={(e) => handleConfigChange('learningRate', parseFloat(e.target.value))}
                min="0.0001"
                max="0.1"
                step="0.0001"
                className="w-full rounded-md border-gray-300 shadow-sm focus:border-blue-500 focus:ring-blue-500"
                disabled={isTraining}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Epochs
              </label>
              <input
                type="number"
                value={config.epochs}
                onChange={(e) => handleConfigChange('epochs', parseInt(e.target.value))}
                min="1"
                max="1000"
                className="w-full rounded-md border-gray-300 shadow-sm focus:border-blue-500 focus:ring-blue-500"
                disabled={isTraining}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Validation Split
              </label>
              <input
                type="number"
                value={config.validationSplit}
                onChange={(e) => handleConfigChange('validationSplit', parseFloat(e.target.value))}
                min="0.1"
                max="0.5"
                step="0.05"
                className="w-full rounded-md border-gray-300 shadow-sm focus:border-blue-500 focus:ring-blue-500"
                disabled={isTraining}
              />
            </div>
          </div>

          {/* Data Augmentation */}
          <div className="flex items-center">
            <input
              type="checkbox"
              id="augmentation"
              checked={config.augmentation}
              onChange={(e) => handleConfigChange('augmentation', e.target.checked)}
              className="rounded border-gray-300 text-blue-600 shadow-sm focus:border-blue-500 focus:ring-blue-500"
              disabled={isTraining}
            />
            <label htmlFor="augmentation" className="ml-2 text-sm text-gray-700">
              Enable Data Augmentation
            </label>
          </div>
        </div>
      )}

      {/* Training Progress */}
      {isTraining && (
        <div className="mb-6">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm font-medium text-gray-700">Training Progress</span>
            <span className="text-sm text-gray-500">{Math.round(progress)}%</span>
          </div>
          <div className="w-full bg-gray-200 rounded-full h-2">
            <div 
              className="bg-blue-600 h-2 rounded-full transition-all duration-300"
              style={{ width: `${progress}%` }}
            ></div>
          </div>
        </div>
      )}

      {/* Training Button */}
      <button
        onClick={handleStartTraining}
        disabled={isTraining}
        className={`w-full py-3 px-4 rounded-md font-medium transition-colors ${
          isTraining
            ? 'bg-gray-400 text-gray-700 cursor-not-allowed'
            : 'bg-blue-600 text-white hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2'
        }`}
      >
        {isTraining ? 'Training in Progress...' : 'Start Training'}
      </button>

      {/* Training Summary */}
      {!isExpanded && (
        <div className="mt-4 text-xs text-gray-500">
          <div>Model: {config.modelType.toUpperCase()}</div>
          <div>Batch Size: {config.batchSize}, Epochs: {config.epochs}</div>
        </div>
      )}
    </div>
  );
};