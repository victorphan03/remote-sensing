import React from 'react';

interface ImageViewerProps {
  imageUrl: string;
  maskUrl?: string;
  alt?: string;
  width?: number;
  height?: number;
  showMask?: boolean;
  maskOpacity?: number;
}

export const ImageViewer: React.FC<ImageViewerProps> = ({
  imageUrl,
  maskUrl,
  alt = "Remote sensing image",
  width = 800,
  height = 600,
  showMask = false,
  maskOpacity = 0.5
}) => {
  return (
    <div className="relative border border-gray-300 rounded-lg overflow-hidden bg-gray-100">
      <div 
        className="relative"
        style={{ width: `${width}px`, height: `${height}px` }}
      >
        {/* Base satellite image */}
        <img
          src={imageUrl}
          alt={alt}
          className="absolute inset-0 w-full h-full object-contain"
          style={{ zIndex: 1 }}
        />
        
        {/* Urban mask overlay */}
        {showMask && maskUrl && (
          <img
            src={maskUrl}
            alt="Urban segmentation mask"
            className="absolute inset-0 w-full h-full object-contain"
            style={{ 
              zIndex: 2, 
              opacity: maskOpacity,
              mixBlendMode: 'multiply'
            }}
          />
        )}
        
        {/* Loading placeholder */}
        {!imageUrl && (
          <div className="absolute inset-0 flex items-center justify-center bg-gray-200">
            <div className="text-gray-500">Loading image...</div>
          </div>
        )}
      </div>
      
      {/* Image controls */}
      <div className="absolute top-2 right-2 bg-white bg-opacity-90 rounded-md p-2 space-y-2">
        {maskUrl && (
          <div className="flex items-center space-x-2">
            <label className="text-xs font-medium text-gray-700">
              Show Mask
            </label>
            <input
              type="checkbox"
              checked={showMask}
              onChange={() => {}}
              className="rounded"
            />
          </div>
        )}
        
        {showMask && maskUrl && (
          <div className="flex items-center space-x-2">
            <label className="text-xs font-medium text-gray-700">
              Opacity
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.1"
              value={maskOpacity}
              onChange={() => {}}
              className="w-16"
            />
          </div>
        )}
      </div>
    </div>
  );
};