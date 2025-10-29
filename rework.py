import cv2
import mediapipe as mp
import numpy as np
import math

# Initialize Mediapipe Hands solution
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def normalize_landmarks(hand_landmarks, wrist, middle_mcp):
    """
    Normalize landmarks based on the distance between the wrist and middle finger MCP.
    """
    # Calculate the reference distance (wrist to middle finger MCP)
    ref_distance = np.linalg.norm(np.array([middle_mcp.x - wrist.x, middle_mcp.y - wrist.y, middle_mcp.z - wrist.z]))

    # Normalize all landmarks
    normalized_landmarks = []
    for landmark in hand_landmarks.landmark:
        normalized_x = (landmark.x - wrist.x) / ref_distance
        normalized_y = (landmark.y - wrist.y) / ref_distance
        normalized_z = (landmark.z - wrist.z) / ref_distance
        normalized_landmarks.append((normalized_x, normalized_y, normalized_z))

    return normalized_landmarks

def calculate_palm_normal(hand_landmarks, handedness_label):
    # Get the three key points for the palm plane
    wrist = hand_landmarks.landmark[0]
    index_mcp = hand_landmarks.landmark[5]
    pinky_mcp = hand_landmarks.landmark[17]

    # Normalize landmarks
    normalized_landmarks = normalize_landmarks(hand_landmarks, wrist, index_mcp)
    wrist_norm = normalized_landmarks[0]
    index_mcp_norm = normalized_landmarks[5]
    pinky_mcp_norm = normalized_landmarks[17]

    # Calculate vectors
    if handedness_label == 'Right':
        vector1 = np.array(index_mcp_norm) - np.array(wrist_norm)
        vector2 = np.array(pinky_mcp_norm) - np.array(wrist_norm)
    else:
        vector1 = np.array(pinky_mcp_norm) - np.array(wrist_norm)
        vector2 = np.array(index_mcp_norm) - np.array(wrist_norm)

    normal_vector = np.cross(vector1, vector2)
    normal_vector /= np.linalg.norm(normal_vector)
    return normal_vector

def classify_hand_view(normal_vector, handedness_label):
    nx, ny, nz = normal_vector
    threshold = 0.7
    side_threshold = 0.3

    if nz > threshold:
        return "Palm"
    elif nz < -threshold:
        return "Back"
    else:
        if handedness_label == 'Right':
            if nx > side_threshold:
                return "Sideways-Left"
            elif nx < -side_threshold:
                return "Sideways-Right"
        else:
            if nx > side_threshold:
                return "Sideways-Right"
            elif nx < -side_threshold:
                return "Sideways-Left"
        return "Other-Sideways"

def calculate_hand_rotation(hand_landmarks):
    # Middle finger MCP joint (landmark 9)
    mmcp = hand_landmarks.landmark[9]
    # Wrist joint (landmark 0)
    wrist = hand_landmarks.landmark[0]

    # Normalize landmarks
    normalized_landmarks = normalize_landmarks(hand_landmarks, wrist, mmcp)
    mmcp_norm = normalized_landmarks[9]
    wrist_norm = normalized_landmarks[0]

    # Calculate the vector from wrist to middle finger MCP
    vector = np.array(mmcp_norm) - np.array(wrist_norm)
    delta_x = vector[0]
    delta_y = vector[1]

    # Calculate the angle in degrees
    angle = math.degrees(math.atan2(delta_y, delta_x))
    angle = (angle + 360) % 360

    # Rotation bucket
    bucket = int(((angle + 22.5) % 360) / 45) % 8

    return angle, bucket

def determine_hand_shape(hand_landmarks):
    """
    Determines the shape of the hand based on finger landmarks.
    """
    # Function to calculate the angle between three points
    def calculate_angle(a, b, c):
        a = np.array([a.x, a.y])
        b = np.array([b.x, b.y])
        c = np.array([c.x, c.y])

        ba = a - b
        bc = c - b

        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)

    # Function to check if a finger is extended
    def is_finger_extended(mcp, pip, dip, tip):
        angle_pip = calculate_angle(mcp, pip, dip)
        angle_dip = calculate_angle(pip, dip, tip)
        return angle_pip > 135 and angle_dip > 135  # Adjust thresholds as needed

    # Function to check if the thumb is extended
    def is_thumb_extended(thumb_cmc, thumb_mcp, thumb_ip, thumb_tip):
        angle_mcp = calculate_angle(thumb_cmc, thumb_mcp, thumb_ip)
        angle_ip = calculate_angle(thumb_mcp, thumb_ip, thumb_tip)
        return angle_mcp > 135 and angle_ip > 135  # Adjust thresholds as needed

    # Get landmarks for each finger
    thumb_cmc = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_CMC]
    thumb_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]

    index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    index_dip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_DIP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

    middle_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    middle_dip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_DIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

    ring_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_MCP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    ring_dip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_DIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]

    pinky_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
    pinky_dip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_DIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    # Determine if each finger is extended
    thumb_extended = is_thumb_extended(thumb_cmc, thumb_mcp, thumb_ip, thumb_tip)
    index_extended = is_finger_extended(index_mcp, index_pip, index_dip, index_tip)
    middle_extended = is_finger_extended(middle_mcp, middle_pip, middle_dip, middle_tip)
    ring_extended = is_finger_extended(ring_mcp, ring_pip, ring_dip, ring_tip)
    pinky_extended = is_finger_extended(pinky_mcp, pinky_pip, pinky_dip, pinky_tip)

    extended_fingers = [thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended]

    # Define hand shapes based on which fingers are extended
    if all(extended_fingers):
        return "Open Hand"
    elif not any(extended_fingers):
        return "Fist"
    elif index_extended and middle_extended and not any([ring_extended, pinky_extended]):
        return "Victory"
    elif index_extended and thumb_extended and not any([middle_extended, ring_extended, pinky_extended]):
        return "Pointing"
    elif thumb_extended and not any([index_extended, middle_extended, ring_extended, pinky_extended]):
        return "Thumbs Up"
    elif index_extended and thumb_extended and pinky_extended and not any([middle_extended, ring_extended]):
        return "Rock On"
    else:
        return "Other Shape"

def calculate_finger_angle(mcp, pip, tip):
    vector1 = np.array([pip.x - mcp.x, pip.y - mcp.y])
    vector2 = np.array([tip.x - pip.x, tip.y - pip.y])
    dot_product = np.dot(vector1, vector2)
    magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
    angle = math.degrees(math.acos(dot_product / magnitude)) if magnitude != 0 else 0
    bucket = int(((angle + 22.5) % 360) / 45) % 8
    return round(angle, 2), bucket

cap = cv2.VideoCapture(2)

# Use Mediapipe Hands model with live video feed
with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        # Flip the frame horizontally for a mirror-like display
        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the image to detect hands
        results = hands.process(image_rgb)

        # Get frame dimensions
        h, w, _ = frame.shape

        # If hands are detected
        if results.multi_hand_landmarks and results.multi_handedness:
            for i, (hand_landmarks, handedness) in enumerate(
                    zip(results.multi_hand_landmarks, results.multi_handedness)):

                # Extract handedness (Left or Right hand)
                handedness_label = handedness.classification[0].label

                # Calculate Palm Normal & Rotation
                normal_vector = calculate_palm_normal(hand_landmarks, handedness_label)
                palm_orientation = classify_hand_view(normal_vector, handedness_label)
                rotation_angle, rotation_bucket = calculate_hand_rotation(hand_landmarks)
                hand_shape = determine_hand_shape(hand_landmarks)

                # Position for Text Display (shift based on hand index)
                y_offset = 30 + (i * 100)

                # Define Finger Joints
                fingers = {
                    "Thumb": (hand_landmarks.landmark[1], hand_landmarks.landmark[2], hand_landmarks.landmark[4]),
                    "Index": (hand_landmarks.landmark[5], hand_landmarks.landmark[6], hand_landmarks.landmark[8]),
                    "Middle": (hand_landmarks.landmark[9], hand_landmarks.landmark[10], hand_landmarks.landmark[12]),
                    "Ring": (hand_landmarks.landmark[13], hand_landmarks.landmark[14], hand_landmarks.landmark[16]),
                    "Pinky": (hand_landmarks.landmark[17], hand_landmarks.landmark[18], hand_landmarks.landmark[20]),
                }

                # Calculate Angles & Display Text
                for j, (finger, (mcp, pip, tip)) in enumerate(fingers.items()):
                    angle, bucket = calculate_finger_angle(mcp, pip, tip)

                    # Get position for text display
                    text_x, text_y = int(pip.x * w), int(pip.y * h) - 10 * j

                    # Display the angle and bucket on the screen
                    cv2.putText(frame, f"{finger}: {angle}° (B{bucket})", (text_x, text_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                # Display Handedness
                cv2.putText(frame, f'Hand: {handedness_label}',
                            (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 0, 0), 2, cv2.LINE_AA)

                # Display Hand Shape
                cv2.putText(frame, f'Shape: {hand_shape}',
                            (10, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2, cv2.LINE_AA)

                # Display Palm Orientation
                cv2.putText(frame, f'Palm: {palm_orientation}',
                            (10, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2, cv2.LINE_AA)

                # Display Hand Rotation
                cv2.putText(frame, f'Rotation: {rotation_angle:.1f}° (Bucket {rotation_bucket})',
                            (10, y_offset + 90), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2, cv2.LINE_AA)

                # Draw hand landmarks
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Show the output frame
        cv2.imshow('Hand Palm and Back Detection', frame)

        # Press ESC to exit
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()