"""
I3D Feature Extractor Module
"""
import torch
from torch.autograd import Variable
from src.data_processing import load_video_frames
from src.pytorch_i3d import InceptionI3d

class I3DFeatureExtractor:
    """
    Feature extractor using I3D (Inflated 3D ConvNet) model
    """
    
    def __init__(self, weights_path, num_frames=64):
        """
        Initialize the I3D feature extractor
        """
        self.num_frames = num_frames
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = self._load_model(weights_path)
        
    def _load_model(self, weights_path):
        """Load the I3D model with pre-trained weights"""
        print(f"Loading I3D model from {weights_path}...")
        print(f"Device: {self.device.upper()}")
        
        i3d = InceptionI3d(400, in_channels=3)
        i3d.replace_logits(157)  # Charades has 157 classes
        
        if self.device == 'cuda':
            i3d.load_state_dict(torch.load(weights_path))
            i3d.cuda()
        else:
            i3d.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
        
        i3d.train(False)
        print("I3D model loaded successfully!")
        return i3d
    
    def extract_features(self, video_path):
        """
        Extract I3D features from a single video
        """
        try:
            # 1. Load and preprocess video using our external function
            vid_data = load_video_frames(video_path, self.num_frames)
            if vid_data is None:
                return None
            
            # 2. Convert to torch tensor
            vid = torch.from_numpy(vid_data).float().unsqueeze(0)
            
            if self.device == 'cuda':
                vid = Variable(vid.cuda())
            else:
                vid = Variable(vid)
            
            # 3. Extract features
            with torch.no_grad():
                features = self.model.extract_features(vid)
            
            # 4. Reshape
            features = features.squeeze()
            if features.dim() == 2:
                features = features.permute(1, 0)
            elif features.dim() == 1:
                features = features.unsqueeze(0)
            else:
                raise ValueError(f"Unexpected feature dimensions: {features.shape}")
            
            return features.cpu().detach().numpy()
            
        except Exception as e:
            print(f"    ERROR: {e}")
            return None