import cv2
import mediapipe as mp
import pickle
import copy
import itertools
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL, CoCreateInstance, GUID
import warnings
# Silence the specific warning from google.protobuf
warnings.filterwarnings("ignore", category=UserWarning, message='SymbolDatabase.GetPrototype')

# --- AUDIO IMPORTS ---
try:
    from pycaw.pycaw import IAudioEndpointVolume, IMMDeviceEnumerator, EDataFlow, ERole
except ImportError:
    print("Error importing pycaw. Please run: pip install --upgrade pycaw comtypes")
    exit()

# --- CONFIGURATION ---
MODEL_PATH = 'model.pkl'
CLASS_NAMES = {0: "Mute", 1: "Vol UP", 2: "Vol DOWN"}

# --- SETUP VOLUME CONTROL (DIRECT COM + INT FIX) ---
try:
    # 1. Define the CLSID for MMDeviceEnumerator
    CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")

    # 2. Create the Enumerator
    enumerator = CoCreateInstance(
        CLSID_MMDeviceEnumerator,
        IMMDeviceEnumerator,
        CLSCTX_ALL
    )

    # 3. Get Default Speaker (Fixed: Force Enum to Integer)
    # EDataFlow.eRender = 0
    # ERole.eMultimedia = 1
    device = enumerator.GetDefaultAudioEndpoint(0, 1)

    # 4. Activate Interface
    interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))

    # Test connection
    current_vol = volume.GetMasterVolumeLevelScalar()
    print(f"Volume Control Connected. Current Volume: {current_vol:.2f}")

except Exception as e:
    print(f"CRITICAL ERROR: Could not connect to Audio. Details: {e}")
    exit()

# --- LOAD MODEL ---
print("Loading model...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print(f"ERROR: Could not find {MODEL_PATH}. Did you run 2_train_model.py?")
    exit()

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)


# --- HELPER FUNCTIONS ---
def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))

    max_value = max(list(map(abs, temp_landmark_list)))

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))
    return temp_landmark_list


# --- MAIN LOOP ---
cap = cv2.VideoCapture(0)
print("System Ready. Show gestures!")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    debug_image = copy.deepcopy(image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = hands.process(image)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # 1. Process Data
            landmark_list = calc_landmark_list(debug_image, hand_landmarks)
            processed_data = pre_process_landmark(landmark_list)

            # 2. Predict Gesture
            prediction = model.predict([processed_data])
            class_id = prediction[0]
            probability = model.predict_proba([processed_data])[0][class_id]

            # 3. Action Logic (Confidence > 0.8)
            current_action = "None"
            if probability > 0.8:
                current_action = CLASS_NAMES.get(class_id, "Unknown")

                # Get current volume
                try:
                    current_vol = volume.GetMasterVolumeLevelScalar()
                except:
                    current_vol = 0.5

                if class_id == 0:  # Fist -> Mute
                    volume.SetMute(1, None)
                    cv2.putText(debug_image, "MUTED", (10, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                elif class_id == 1:  # Thumbs Up -> Vol UP
                    volume.SetMute(0, None)
                    new_vol = min(current_vol + 0.01, 1.0)
                    volume.SetMasterVolumeLevelScalar(new_vol, None)

                elif class_id == 2:  # Open Palm -> Vol DOWN
                    new_vol = max(current_vol - 0.01, 0.0)
                    volume.SetMasterVolumeLevelScalar(new_vol, None)

            # 4. Visualization
            cv2.putText(debug_image, f"Gesture: {current_action}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(debug_image, f"Conf: {probability:.2f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            mp_drawing.draw_landmarks(
                debug_image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Hand Gesture Volume Control', debug_image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()