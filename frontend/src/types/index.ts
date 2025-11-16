export interface User {
  id: string;
  email: string;
  name: string;
  created_at: string;
}

export interface Project {
  id: string;
  name: string;
  description?: string;
  user_id: string;
  created_at: string;
  updated_at: string;
  status: 'active' | 'archived';
}

export interface RemoteSensingImage {
  id: string;
  project_id: string;
  filename: string;
  gcs_path: string;
  signed_url?: string;
  width: number;
  height: number;
  bands: number;
  acquisition_date?: string;
  created_at: string;
}

export interface UrbanMask {
  id: string;
  image_id: string;
  filename: string;
  gcs_path: string;
  signed_url?: string;
  mask_type: 'ground_truth' | 'prediction';
  confidence_score?: number;
  created_at: string;
}

export interface TrainingJob {
  id: string;
  project_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  model_type: string;
  hyperparameters: Record<string, any>;
  progress: number;
  logs?: string;
  model_path?: string;
  metrics?: Record<string, number>;
  started_at?: string;
  completed_at?: string;
  created_at: string;
}

export interface Model {
  id: string;
  project_id: string;
  name: string;
  model_type: string;
  gcs_path: string;
  metrics: Record<string, number>;
  hyperparameters: Record<string, any>;
  is_active: boolean;
  created_at: string;
}

export interface PredictionJob {
  id: string;
  project_id: string;
  model_id: string;
  image_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  result_mask_id?: string;
  confidence_threshold: number;
  created_at: string;
}

export interface AuthState {
  user: User | null;
  token: string | null;
  isAuthenticated: boolean;
}