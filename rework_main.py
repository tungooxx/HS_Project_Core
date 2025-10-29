import os
import cv2
import mediapipe as mp
import numpy as np
import math
from tool import *
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands                                                                        
POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS                                                          
LEFT_HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS                                                    
RIGHT_HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS                                                   
DATA_PATH = os.path.join('Rework_Data_short')                                                              
# actions = np.array(["Nghi hoc"])                                                                   
actions = np.array(["Dia Chi"]) # Original (["Xin chao","Tu Choi","Le Halloween","Ruc Ro","May Man","Nhan Vien","Dia Chi","San Truong","Thay","Toi","Khong quen","Nghi Hoc","Tiep tan"])
# Bad Data: San Truong,Nghi Hoc
# Video
no_sequences = 10

# Frame      q                                                                                          
sequence_length = 40

for action in actions:
    for sequence in range(no_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass


# def compute_distances(landmarks, connections):
#     distances = []
#     for connection in connections:
#         start_idx, end_idx = connection
#         start_point = landmarks[start_idx]
#         end_point = landmarks[end_idx]
#         # Compute Euclidean distance
#         distance = np.linalg.norm(np.array([start_point.x, start_point.y, start_point.z]) -
#                                   np.array([end_point.x, end_point.y, end_point.z]))
#         distances.append(distance)
#     return distances



cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
# Set mediapipe model
mp_holistic = mp.solutions.holistic  # Holistic model
mp_drawing = mp.solutions.drawing_utils  # Drawing utilities
with mp_holistic.Holistic(min_detection_confidence=0.3, min_tracking_confidence=0.3,model_complexity=1) as holistic:
    for action in actions:

        for sequence in range(no_sequences):

            for frame_num in range(sequence_length):

                ret, frame = cap.read()

                image, results = mediapipe_detection(frame, holistic)

                draw_styled_landmarks(image, results)



                if frame_num == 0:
                    cv2.putText(image, 'STARTING COLLECTION', (120, 300),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, 'Collecting for {} Video Number {}'.format(action, sequence), (15, 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.imshow('OpenCV Feed', image)
                    cv2.waitKey(2000)  # Setting
                else:
                    cv2.putText(image, 'Collecting for {} Video Number {}'.format(action, sequence), (15, 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.imshow('OpenCV Feed', image)



                left_hand_orientation_encoded = [0, 0, 0, 0, 0]
                right_hand_orientation_encoded = [0, 0, 0, 0, 0]
                calculate_left_rotation_encoded = [0] * 8
                calculate_right_rotation_encoded = [0] * 8
                determine_lhand_shape_encoded = [0] * 7
                determine_rhand_shape_encoded = [0] * 7
                finger_lencoded = [0] * 40
                finger_rencoded = [0] * 40

                # Determine hand orientation (if detected)
                if results.pose_landmarks or results.left_hand_landmarks or results.right_hand_landmarks:
                    pose_landmarks = np.array(
                        [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark])
                    left_hand_landmarks = np.array([[lm.x, lm.y, lm.z] for lm in
                                                    results.left_hand_landmarks.landmark]) if results.left_hand_landmarks else None
                    right_hand_landmarks = np.array([[lm.x, lm.y, lm.z] for lm in
                                                     results.right_hand_landmarks.landmark]) if results.right_hand_landmarks else None

                    # Normalize holistic landmarks
                    pose_landmarks, left_hand_landmarks, right_hand_landmarks = PoseNormalizer.normalize_holistic(
                        pose_landmarks, left_hand_landmarks, right_hand_landmarks
                    )
                    keypoints = extract_keypoints(pose_landmarks,left_hand_landmarks,right_hand_landmarks)
                    if left_hand_landmarks is not None:
                        normal_vector_left = calculate_palm_normal(left_hand_landmarks, 'Left')
                        left_hand_orientation_encoded = classify_hand_view(normal_vector_left, 'Left')
                        calculate_left_rotation_encoded = calculate_hand_rotation(left_hand_landmarks)
                        determine_lhand_shape_encoded = determine_hand_shape(left_hand_landmarks)
                        finger_lencoded = one_hot_finger(left_hand_landmarks)
                    if right_hand_landmarks is not None:
                        normal_vector_right = calculate_palm_normal(right_hand_landmarks, 'Right')
                        right_hand_orientation_encoded = classify_hand_view(normal_vector_right, 'Right')
                        calculate_right_rotation_encoded = calculate_hand_rotation(right_hand_landmarks)
                        determine_rhand_shape_encoded = determine_hand_shape(right_hand_landmarks)
                        finger_rencoded = one_hot_finger(right_hand_landmarks)


                    # Export keypoints
                    keypoints = np.concatenate([keypoints, left_hand_orientation_encoded, right_hand_orientation_encoded,
                                                calculate_left_rotation_encoded, calculate_right_rotation_encoded,
                                                determine_lhand_shape_encoded, determine_rhand_shape_encoded,finger_lencoded,finger_rencoded])
                    npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                    np.save(npy_path, keypoints)

                if cv2.waitKey(10) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                                                                            