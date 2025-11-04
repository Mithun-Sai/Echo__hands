import requests, mediapipe as mp, cv2, time, threading
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

show_window = False

def show_image():
    imgpath = "pikachu.jpg"
    img = cv2.imread(imgpath, cv2.IMREAD_COLOR)
    global show_window
    cv2.namedWindow("pika")
    cv2.imshow("pika", img)
    """
    cv2.resizeWindow("pika", 1300, 700)
    target_height = 700
    original_height, original_width = img.shape[:2]
    ratio = target_height / original_height #target/orginal
    new_width = int(original_width * ratio)
    new_dimensions = (new_width, target_height)
    resized_img = cv2.resize(img, new_dimensions, interpolation=cv2.INTER_AREA)
    """

    while show_window:
        if cv2.waitKey(100) & 0xff == 27:
            show_window = False
            break
        if cv2.getWindowProperty("pika", cv2.WND_PROP_VISIBLE) < 1:
            show_window = False
            break
    cv2.destroyAllWindows()

def addtimestamp(frame):
    timestamp = time.strftime("%Y-%M-%D %H:%M:%S")
    cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

def videocapture():
    global show_window
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    #gesture recognize
    BaseOptions = mp.tasks.BaseOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    GestureRecognizer = mp.tasks.vision.GestureRecognizer
    GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path="gesture_recognizer.task"),
        running_mode=VisionRunningMode.IMAGE
    )
    recognizer = GestureRecognizer.create_from_options(options)

    cv2.namedWindow("Live Feed")
    while show_window:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = recognizer.recognize(mp_image)

        if result.gestures:
            gesture = result.gestures[0][0].category_name
            score = result.gestures[0][0].score
            print(f"[+] Detected gesture: {gesture} ({score:.2f})")
            # Display gesture on frame
            cv2.putText(frame, f"{gesture}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        addtimestamp(frame)
        cv2.imshow("Live Feed", frame)
        if cv2.waitKey(1) & 0xff == 27:
            show_window = False 
            break
        if cv2.getWindowProperty("Live Feed", cv2.WND_PROP_VISIBLE) < 1:
            show_window = False
            break
    cap.release()
    cv2.destroyAllWindows()


while True:
    try:
        user_input = input(">>> ")
        if(user_input == "show"):
            if not show_window:
                show_window = True
                threading.Thread(target=show_image, daemon=True).start()
            else:
                print("[!]  Window already open.")
        
        elif(user_input=="video"):
            if not show_window:
                show_window = True
                threading.Thread(target=videocapture, daemon=True).start()
            else:
                print("[!]  Window already open.")

        elif(user_input=="close"):
            show_window = False
        
        elif(user_input=="exit"):
            show_window = False
            print("\n\n[+] Program closed Safely.")
            break

    except KeyboardInterrupt:
        print("\n\n[+] Program closed Safely.")
        cv2.destroyAllWindows()
        break