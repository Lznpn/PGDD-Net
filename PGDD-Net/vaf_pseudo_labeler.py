#!/usr/bin/env python3

import os
import sys
import argparse
import dlib
import cv2
import numpy as np
from tqdm import tqdm
import json
import glob
from utils import *
from sklearn.cluster import KMeans
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

def extract_vaf(face_crop_list, landmarks_list, scale=256):
    flag = True
    feature_vector = None
    landmarks = landmarks_list[0].copy()
    face_crop = face_crop_list[0]
    
    # Check eye and mouth status
    mouth_open = classify_mouth_open(landmarks)
    eyes_open = classify_eyes_open(landmarks)
    
    # Extract improved boundary features
    boundary_features = extract_features_boundary(landmarks, face_crop, scale=scale)
    
    if eyes_open and mouth_open:
        features_eyes = extract_features_eyes(landmarks, face_crop, scale=scale)
        features_mouth = extract_features_mouth(landmarks, face_crop, scale=scale)
        
        if features_eyes is not None and features_mouth is not None and boundary_features is not None:
            feature_vector = np.concatenate((features_eyes, features_mouth, boundary_features))
    else:
        flag = False
    
    valid_segmentation = feature_vector is not None
    return feature_vector, valid_segmentation, flag

LAW_MASKS = generate_law_filters()

def extract_features_eyes(landmarks, face_crop, scale=256):
    # generate mask for eyes
    l_eye_marks = landmarks[LEYE_LM]
    r_eye_marks = landmarks[REYE_LM]
    l_eye_mask = generate_convex_mask(face_crop[..., 0].shape, l_eye_marks[..., 0], l_eye_marks[..., 1])
    r_eye_mask = generate_convex_mask(face_crop[..., 0].shape, r_eye_marks[..., 0], r_eye_marks[..., 1])
    eye_mask = np.logical_or(l_eye_mask, r_eye_mask)
    eye_mask = eye_mask.astype(dtype=np.uint8)
    if np.sum(eye_mask) < 10:
        return None

    energy_features = extract_features_mask(face_crop, eye_mask)

    return energy_features


def extract_features_mouth(landmarks, face_crop, scale=200):
    mouth_marks = landmarks[MOUTH_LM]
    mouth_mask = generate_convex_mask(face_crop[..., 0].shape, mouth_marks[..., 0], mouth_marks[..., 1])
    mouth_mask = mouth_mask.astype(dtype=np.uint8)

    # resize input
    out_size = new_size(face_crop.shape[1], face_crop.shape[0], large_dim=scale)
    mouth_mask = cv2.resize(mouth_mask, (out_size[1], out_size[0]), interpolation=cv2.INTER_NEAREST)
    face_crop = cv2.resize(face_crop, (out_size[1], out_size[0]), interpolation=cv2.INTER_LINEAR)

    # segment mouth
    mouth_idxs = np.where(mouth_mask != 0)
    img_intensity = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
    mouth_values = img_intensity[mouth_idxs]

    # cluster teeth, mouth
    mouth_values = mouth_values.reshape(-1, 1)
    kmeans = KMeans(n_clusters=2, random_state=0).fit(mouth_values)
    kmeans_pred = kmeans.predict(mouth_values)

    mouth_idxs_array = np.asarray(mouth_idxs)
    bright_cluster = np.argmax(kmeans.cluster_centers_)
    mouth_idx_select = mouth_idxs_array[..., np.where(kmeans_pred == bright_cluster)[0]]

    teeth_mask = np.zeros_like(mouth_mask)
    teeth_mask[mouth_idx_select[0], mouth_idx_select[1]] = 1
    teeth_mask = np.logical_and(mouth_mask, teeth_mask)

    num_pix = np.sum(teeth_mask)
    total_pix = np.sum(mouth_mask)

    if total_pix <= 0:
        return None
    percentage = num_pix / float(total_pix)
    if percentage < 0.01:
        return None

    energy_features = extract_features_mask(face_crop, teeth_mask)

    return energy_features

def extract_features_boundary(landmarks, face_crop, scale=256):
    # Create facial contour points - using jawline and forehead line
    jaw_points = landmarks[0:17].astype(int)  
    
    # Create forehead line (estimated using points above the eyebrows)
    left_eyebrow = landmarks[17:22]
    right_eyebrow = landmarks[22:27]
    leye_marks = landmarks[36:42]
    reye_marks = landmarks[42:48]

    # Find the horizontal range of the eyebrows
    combined_eyebrows = np.vstack([left_eyebrow, right_eyebrow])
    min_x = int(np.min(combined_eyebrows[:, 0]))  
    max_x = int(np.max(combined_eyebrows[:, 0]))

    # Dynamically adjust forehead height based on eye-eyebrow distance
    eye_upper_y = int((np.min(leye_marks[:,1]) + np.min(reye_marks[:,1])) / 2)
    eyebrow_lower_y = int(np.max(combined_eyebrows[:,1]))
    eye_brow_distance = eyebrow_lower_y - eye_upper_y
    forehead_y = max(0, int(eye_upper_y - eye_brow_distance * 1.2))

    # Generate forehead points
    num_points = 10
    x_points = np.linspace(min_x, max_x, num_points).astype(int)
    mid_x = (min_x + max_x) // 2
    curve_height = int(eye_brow_distance * 0.3)
    forehead_points = []
    for x in x_points:
        dx = (x - mid_x) / (max_x - min_x + 1e-6)  # Prevent division by zero
        y_offset = int(curve_height * (1 - (dx ** 2)))
        forehead_points.append([x, forehead_y - y_offset])
    forehead_points = np.array(forehead_points, dtype=np.int32)

    # Ensure the polygon is closed
    chin_center = landmarks[8].astype(np.int32).reshape(1, 2)
    face_outline = np.vstack([
        jaw_points,
        chin_center, 
        np.flip(forehead_points, axis=0)
    ])

    # Create facial boundary mask
    h, w = face_crop.shape[:2]
    face_mask = np.zeros((h, w), dtype=np.uint8)
    
    # Use convex hull for processing and filling
    hull = cv2.convexHull(face_outline)
    cv2.fillPoly(face_mask, [hull], 255)
    
    # Create inner and outer boundaries
    kernel_size = max(3, int(min(h, w) * 0.03))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    inner_mask = cv2.erode(face_mask, kernel, iterations=1)
    outer_mask = cv2.dilate(face_mask, kernel, iterations=1)
    
    inner_boundary = face_mask - inner_mask
    outer_boundary = outer_mask - face_mask
    
    if np.sum(inner_boundary) < 10 or np.sum(outer_boundary) < 10:
        return None
    
    inner_energy_features = extract_features_mask(face_crop, inner_boundary)
    outer_energy_features = extract_features_mask(face_crop, outer_boundary)
    
    # concatenate features 
    boundary_features = np.concatenate((
        inner_energy_features, 
        outer_energy_features,
    ))
    
    return boundary_features

def args_func():
    parser = argparse.ArgumentParser()
    parser.add_argument('--unlabeled_data_path', type=str, default='/home/dataset')
    parser.add_argument('--output_path', type=str, default='./output')
    parser.add_argument('--face_detector_path', type=str, default='/home/shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--num_workers', type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args()
    return args

def main():
    args = args_func()
    unlabeled_data_path = args.unlabeled_data_path
    face_detector_path = args.face_detector_path
    output_path = args.output_path
    num_workers = args.num_workers

    # Create output directory if it doesn't exist
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # Load Unlabeled Data 
    unlabeled_data_list = glob.glob(os.path.join(unlabeled_data_path, '*'))
    image_extensions = ['.jpg', '.jpeg', '.png']
    unlabeled_data_list = [file for file in unlabeled_data_list if
                           os.path.splitext(file.lower())[1] in image_extensions]

    # Extract VAF
    vaf_list = []
    img_name_list = []
    total_files = len(unlabeled_data_list)
    
    # Process images in parallel
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Map with index to preserve order
        futures = [executor.submit(process_image, file, face_detector_path, i) 
                 for i, file in enumerate(unlabeled_data_list)]
        
        with tqdm(total=total_files, desc='Extracting VAF', unit='file') as pbar:
            results = []
            for future in futures:
                result = future.result()
                if result is not None:
                    results.append(result)
                pbar.update(1)
    
    results.sort(key=lambda x: x[0])
    
    # Extract results, skipping the index
    for _, img_name, vaf in results:
        img_name_list.append(img_name)
        vaf_list.append(vaf)

    # Apply feature standardization
    scaler = StandardScaler()
    vaf_list_scaled = scaler.fit_transform(vaf_list)
    
    # Use PCA for dimensionality reduction
    pca = PCA(n_components=0.98)
    vaf_list_processed = pca.fit_transform(vaf_list_scaled)

    # Clustering
    gmm = GaussianMixture(n_components=2, covariance_type='full', init_params='kmeans')
    cluster_label = gmm.fit_predict(vaf_list_processed) 

    # Assignment Pseudo-labels
    data = list(zip(img_name_list, cluster_label))
    print(data)

    video_label_counts = {}

    for image, label in data:
        video_name = image.split("_")[0]

        if video_name not in video_label_counts:
            video_label_counts[video_name] = {}

        if label not in video_label_counts[video_name]:
            video_label_counts[video_name][label] = 1  
        else:
            video_label_counts[video_name][label] += 1  


    video_pseudo_labels = {video: max(label_counts, key=label_counts.get) for video, label_counts in
                           video_label_counts.items()}
    pseudo_video = [{"video name": video, "video label": str(label)} for video, label in video_pseudo_labels.items()]

    image_pseudo_label_dict = {}

    for filename in os.listdir(unlabeled_data_path):
        video_name = filename.split('_')[0]
        label = None
        for video in pseudo_video:
            if video['video name'] == video_name:
                label = video['video label']
                break
        
        if label is not None: 
            image_pseudo_label_dict[filename] = label

    output_file = 'image_pseudo_labels.json'
    with open(os.path.join(output_path, output_file), 'w') as f:
        json.dump(image_pseudo_label_dict, f, indent=4)

    print(f"The data has successfully been written to the file: {os.path.join(output_path, output_file)}")

if __name__ == '__main__':
    main()