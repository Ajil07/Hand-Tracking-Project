import cv2
import mediapipe as mp
print("PROGRAM STARTED")

# ==========================================
# 1. MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

RunningMode = (
    mp.tasks.vision.RunningMode
)


# ==========================================
# 2. HAND TRACKER CONFIGURATION
# ==========================================

options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),

    running_mode=RunningMode.VIDEO,

    num_hands=2,

    min_hand_detection_confidence=0.5,

    min_hand_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


# ==========================================
# 3. CREATE HAND TRACKER
# ==========================================
print("CREATING HAND TRACKER")

hand_tracker = HandLandmarker.create_from_options(
    options
)
print("HAND TRACKER CREATED")

# ==========================================
# 4. OPEN CAMERA
# ==========================================

camera = cv2.VideoCapture(0)
print("CAMERA OPENING")

if not camera.isOpened():

    print("ERROR: Camera could not be opened.")

    hand_tracker.close()

    exit()

print("CAMERA CHECK PASSED")
# ==========================================
# 5. MAIN LOOP
# ==========================================

frame_timestamp_ms = 0


try:

    while True:

        # Read camera frame
        success, frame = camera.read()


        if not success:

            print("ERROR: Could not read camera frame.")

            break


        # Mirror the camera image
        frame = cv2.flip(frame, 1)


        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # Convert image to MediaPipe format
        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_frame
        )


        # Increase timestamp
        frame_timestamp_ms += 33


        # Detect hands
        result = hand_tracker.detect_for_video(

            mp_image,

            frame_timestamp_ms
        )


        # ==========================================
        # 6. DRAW LANDMARKS
        # ==========================================

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                # Draw all 21 landmarks
                for landmark in hand:

                    x = int(

                        landmark.x
                        * frame.shape[1]
                    )


                    y = int(

                        landmark.y
                        * frame.shape[0]
                    )


                    cv2.circle(

                        frame,

                        (x, y),

                        5,

                        (0, 255, 0),

                        -1
                    )


                # Index fingertip = landmark 8
                index_tip = hand[8]


                index_x = int(

                    index_tip.x
                    * frame.shape[1]
                )


                index_y = int(

                    index_tip.y
                    * frame.shape[0]
                )


                # Highlight index finger
                cv2.circle(

                    frame,

                    (index_x, index_y),

                    20,

                    (255, 0, 255),

                    3
                )


        # ==========================================
        # 7. DISPLAY WINDOW
        # ==========================================

        cv2.imshow(

            "Hand Tracking",

            frame
        )


        # ==========================================
        # 8. SAFE EXIT CONTROLS
        # ==========================================

        key = cv2.waitKey(1) & 0xFF


        # Press Q to quit
        if key == ord("q"):

            break


        # Press ESC to quit
        if key == 27:

            break


finally:

    # ==========================================
    # 9. CLEANUP
    # ==========================================

    camera.release()

    hand_tracker.close()

    cv2.destroyAllWindows()

    print("Program safely stopped.")
