import React, { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import { ImageViewer } from '../components/ImageViewer';
import { TrainingControls } from '../components/TrainingControls';
import { useProjectStore } from '../stores/projectStore';

export const ProjectView: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const { 
    currentProject, 
    selectedImage, 
    selectedMask,
    images,
    masks,
    trainingJobs 
  } = useProjectStore();
  
  const [showMask, setShowMask] = useState(false);
  const [maskOpacity, setMaskOpacity] = useState(0.5);

  useEffect(() => {
    if (id) {
      // TODO: Load project data and images
      console.log('Loading project:', id);
    }
  }, [id]);

  const handleStartTraining = (config: any) => {
    console.log('Starting training with config:', config);
    // TODO: Implement training API call
  };

  const currentTrainingJob = trainingJobs.find(job => job.status === 'running');

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center py-6">
            <div className="flex items-center">
              <button 
                onClick={() => window.history.back()}
                className="mr-4 text-gray-600 hover:text-gray-900"
              >
                ← Back
              </button>
              <h1 className="text-3xl font-bold text-gray-900">
                {currentProject?.name || 'Project'}
              </h1>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto py-6 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          
          {/* Image Viewer - Takes up 2/3 on large screens */}
          <div className="lg:col-span-2">
            <div className="bg-white rounded-lg shadow p-6">
              <h2 className="text-xl font-semibold text-gray-900 mb-4">
                Remote Sensing Image
              </h2>
              
              {selectedImage ? (
                <div className="space-y-4">
                  <ImageViewer
                    imageUrl={selectedImage.signed_url || ''}
                    maskUrl={selectedMask?.signed_url}
                    alt={selectedImage.filename}
                    showMask={showMask}
                    maskOpacity={maskOpacity}
                  />
                  
                  {/* Image Controls */}
                  <div className="flex items-center justify-between bg-gray-50 p-4 rounded-md">
                    <div className="flex items-center space-x-4">
                      <label className="flex items-center">
                        <input
                          type="checkbox"
                          checked={showMask}
                          onChange={(e) => setShowMask(e.target.checked)}
                          className="rounded border-gray-300"
                        />
                        <span className="ml-2 text-sm font-medium text-gray-700">
                          Show Urban Mask
                        </span>
                      </label>
                      
                      {showMask && (
                        <div className="flex items-center space-x-2">
                          <label className="text-sm font-medium text-gray-700">
                            Opacity:
                          </label>
                          <input
                            type="range"
                            min="0"
                            max="1"
                            step="0.1"
                            value={maskOpacity}
                            onChange={(e) => setMaskOpacity(parseFloat(e.target.value))}
                            className="w-24"
                          />
                          <span className="text-sm text-gray-500">
                            {Math.round(maskOpacity * 100)}%
                          </span>
                        </div>
                      )}
                    </div>
                    
                    <div className="text-sm text-gray-500">
                      <div>File: {selectedImage.filename}</div>
                      <div>Size: {selectedImage.width} × {selectedImage.height}</div>
                      {selectedImage.bands && (
                        <div>Bands: {selectedImage.bands}</div>
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex items-center justify-center h-96 bg-gray-100 rounded-lg">
                  <div className="text-center">
                    <p className="text-gray-500 mb-4">No image selected</p>
                    <button className="bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-md">
                      Upload Image
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Controls Sidebar - Takes up 1/3 on large screens */}
          <div className="space-y-6">
            
            {/* Training Controls */}
            <TrainingControls
              onStartTraining={handleStartTraining}
              isTraining={!!currentTrainingJob}
              progress={currentTrainingJob?.progress}
            />
            
            {/* Image List */}
            <div className="bg-white rounded-lg shadow p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">
                Project Images
              </h3>
              
              {images.length === 0 ? (
                <div className="text-center py-6">
                  <p className="text-gray-500 mb-4">No images uploaded</p>
                  <button className="bg-green-600 hover:bg-green-700 text-white px-4 py-2 rounded-md text-sm">
                    Upload Images
                  </button>
                </div>
              ) : (
                <div className="space-y-2 max-h-64 overflow-y-auto">
                  {images.map((image) => (
                    <div
                      key={image.id}
                      className={`p-3 rounded-md cursor-pointer transition-colors ${
                        selectedImage?.id === image.id
                          ? 'bg-blue-50 border-2 border-blue-200'
                          : 'bg-gray-50 hover:bg-gray-100'
                      }`}
                      onClick={() => {
                        // TODO: Set selected image
                        console.log('Selected image:', image.id);
                      }}
                    >
                      <div className="text-sm font-medium text-gray-900 truncate">
                        {image.filename}
                      </div>
                      <div className="text-xs text-gray-500">
                        {image.width} × {image.height}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
            
            {/* Training Jobs History */}
            <div className="bg-white rounded-lg shadow p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">
                Training History
              </h3>
              
              {trainingJobs.length === 0 ? (
                <p className="text-gray-500 text-sm">No training jobs yet</p>
              ) : (
                <div className="space-y-2 max-h-48 overflow-y-auto">
                  {trainingJobs.map((job) => (
                    <div key={job.id} className="p-3 bg-gray-50 rounded-md">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-medium text-gray-900">
                          {job.model_type.toUpperCase()}
                        </span>
                        <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${
                          job.status === 'completed' ? 'bg-green-100 text-green-800' :
                          job.status === 'running' ? 'bg-blue-100 text-blue-800' :
                          job.status === 'failed' ? 'bg-red-100 text-red-800' :
                          'bg-gray-100 text-gray-800'
                        }`}>
                          {job.status}
                        </span>
                      </div>
                      <div className="text-xs text-gray-500 mt-1">
                        {new Date(job.created_at).toLocaleDateString()}
                      </div>
                      {job.progress > 0 && (
                        <div className="w-full bg-gray-200 rounded-full h-1 mt-2">
                          <div 
                            className="bg-blue-600 h-1 rounded-full"
                            style={{ width: `${job.progress}%` }}
                          ></div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
};