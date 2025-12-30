from keras.models import model_from_json
import cv2
import numpy as np
import pyttsx3
import time

# Load model
json_file = open("model64x64.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("model64x64.h5")

def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1,64,64,1)
    return feature/255.0

cap = cv2.VideoCapture(0)

# Labels: A-Z + blank/space
label = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L',
         'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
         'blank', 'space']

word = ""
sentence = ""
engine = pyttsx3.init()

# Control speed
last_prediction = ""
last_time = time.time()
prediction_delay = 0.5  # seconds between adding letters (adjustable)

while True:
    _, frame = cap.read()
    h, w, _ = frame.shape

    # Draw rectangle for gesture area
    cv2.rectangle(frame,(0,40),(300,300),(0, 165, 255),1)
    cropframe = frame[40:300,0:300]
    cropframe = cv2.cvtColor(cropframe, cv2.COLOR_BGR2GRAY)
    cropframe = cv2.resize(cropframe,(64,64))
    cropframe = extract_features(cropframe)

    # Predict
    pred = model.predict(cropframe)
    prediction_label = label[pred.argmax()]

    # Only add new letter if prediction changes and delay has passed
    current_time = time.time()
    if prediction_label != last_prediction and (current_time - last_time) > prediction_delay:
        if prediction_label in ['blank', 'space']:
            word += " "
        else:
            word += prediction_label
        last_prediction = prediction_label
        last_time = current_time

    # Draw bottom info bar
    cv2.rectangle(frame, (0, h-120), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"Word: {word}", (10, h-90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Sentence: {sentence}", (10, h-60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Press 's' to Speak | 'c' to Clear Word | 'q' to Quit", (10, h-30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Sign Language Detection", frame)
    
    key = cv2.waitKey(1) & 0xFF

    # Speak current word and add to sentence
    if key == ord('s'):
        try:
            engine.say(word)
            engine.runAndWait()
            sentence += word + " "
            word = ""
        except Exception as e:
            print("TTS error:", e)

    # Clear current word
    if key == ord('c'):
        word = ""

    # Quit program
    if key == ord('q'):
        engine.stop()  # Stop pyttsx3 properly
        break

cap.release()
cv2.destroyAllWindows()
