
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.model_zoo import load_url
from scipy.special import expit

from blazeface import FaceExtractor, BlazeFace, VideoReader
from architectures import fornet, weights
from isplutils import utils

def process_video(video_path, model, dataset, threshold, frames):
    net_model = model
    train_db = dataset
    
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    face_policy = 'scale'
    face_size = 224
    frames_per_video = frames

    model_url = weights.weight_url['{:s}_{:s}'.format(net_model,train_db)]
    net = getattr(fornet,net_model)().eval().to(device)
    net.load_state_dict(load_url(model_url,map_location=device,check_hash=True))

    transf = utils.get_transformer(face_policy, face_size, net.get_normalizer(), train=False)

    facedet = BlazeFace().to(device)
    facedet.load_weights("blazeface/blazeface.pth")
    facedet.load_anchors("blazeface/anchors.npy")
    videoreader = VideoReader(verbose=False)
    video_read_fn = lambda x: videoreader.read_frames(x, num_frames=frames_per_video)
    face_extractor = FaceExtractor(video_read_fn=video_read_fn,facedet=facedet)

    vid_fake_faces = face_extractor.process_video(video_path)

    if not vid_fake_faces:
        return 'real', 0.0

    valid_faces = [frame['faces'][0] for frame in vid_fake_faces if len(frame['faces'])]
    if not valid_faces:
        return 'real', 0.0
        
    faces_fake_t = torch.stack( [ transf(image=face)['image'] for face in valid_faces ] )
    
    with torch.no_grad():
        features = net.features(faces_fake_t.to(device))
        x = net.efficientnet._dropout(features)
        x = net.classifier(x)
        faces_fake_pred = x.cpu().numpy().flatten()
        
        score = expit(faces_fake_pred.mean())
        if score > threshold:
             return 'fake', score
        else:
             return 'real', score

def process_image(image, model, dataset, threshold):
    net_model = model
    train_db = dataset
    
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    face_policy = 'scale'
    face_size = 224

    model_url = weights.weight_url['{:s}_{:s}'.format(net_model,train_db)]
    net = getattr(fornet,net_model)().eval().to(device)
    net.load_state_dict(load_url(model_url,map_location=device,check_hash=True))

    transf = utils.get_transformer(face_policy, face_size, net.get_normalizer(), train=False)

    facedet = BlazeFace().to(device)
    facedet.load_weights("blazeface/blazeface.pth")
    facedet.load_anchors("blazeface/anchors.npy")
    
    face_extractor = FaceExtractor(facedet=facedet)
    
    img_pil = Image.open(image)
    frame_dict = face_extractor.process_image(img=img_pil)
    
    if not frame_dict['faces']:
        return 'no faces found', 0.5
        
    faces_list = frame_dict['faces']
    faces_t = torch.stack( [ transf(image=f)['image'] for f in faces_list ] )
    
    with torch.no_grad():
        features = net.features(faces_t.to(device))
        x = net.efficientnet._dropout(features)
        x = net.classifier(x)
        preds = x.cpu().numpy().flatten()
        
        score = expit(preds.mean())
        
        if score > threshold:
            return 'fake', score
        else:
            return 'real', score
