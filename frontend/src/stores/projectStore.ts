import { create } from 'zustand';
import { Project, RemoteSensingImage, UrbanMask, TrainingJob, Model } from '../types';

interface ProjectStore {
  currentProject: Project | null;
  projects: Project[];
  images: RemoteSensingImage[];
  masks: UrbanMask[];
  trainingJobs: TrainingJob[];
  models: Model[];
  selectedImage: RemoteSensingImage | null;
  selectedMask: UrbanMask | null;
  
  // Actions
  setCurrentProject: (project: Project | null) => void;
  setProjects: (projects: Project[]) => void;
  addProject: (project: Project) => void;
  updateProject: (project: Project) => void;
  
  setImages: (images: RemoteSensingImage[]) => void;
  addImage: (image: RemoteSensingImage) => void;
  setSelectedImage: (image: RemoteSensingImage | null) => void;
  
  setMasks: (masks: UrbanMask[]) => void;
  addMask: (mask: UrbanMask) => void;
  setSelectedMask: (mask: UrbanMask | null) => void;
  
  setTrainingJobs: (jobs: TrainingJob[]) => void;
  addTrainingJob: (job: TrainingJob) => void;
  updateTrainingJob: (job: TrainingJob) => void;
  
  setModels: (models: Model[]) => void;
  addModel: (model: Model) => void;
}

export const useProjectStore = create<ProjectStore>((set, get) => ({
  currentProject: null,
  projects: [],
  images: [],
  masks: [],
  trainingJobs: [],
  models: [],
  selectedImage: null,
  selectedMask: null,

  setCurrentProject: (project) => set({ currentProject: project }),
  
  setProjects: (projects) => set({ projects }),
  
  addProject: (project) => set((state) => ({
    projects: [...state.projects, project]
  })),
  
  updateProject: (project) => set((state) => ({
    projects: state.projects.map(p => p.id === project.id ? project : p),
    currentProject: state.currentProject?.id === project.id ? project : state.currentProject
  })),
  
  setImages: (images) => set({ images }),
  
  addImage: (image) => set((state) => ({
    images: [...state.images, image]
  })),
  
  setSelectedImage: (image) => set({ selectedImage: image }),
  
  setMasks: (masks) => set({ masks }),
  
  addMask: (mask) => set((state) => ({
    masks: [...state.masks, mask]
  })),
  
  setSelectedMask: (mask) => set({ selectedMask: mask }),
  
  setTrainingJobs: (jobs) => set({ trainingJobs: jobs }),
  
  addTrainingJob: (job) => set((state) => ({
    trainingJobs: [...state.trainingJobs, job]
  })),
  
  updateTrainingJob: (job) => set((state) => ({
    trainingJobs: state.trainingJobs.map(j => j.id === job.id ? job : j)
  })),
  
  setModels: (models) => set({ models }),
  
  addModel: (model) => set((state) => ({
    models: [...state.models, model]
  })),
}));