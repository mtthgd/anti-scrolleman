import cv2 
import time
import subprocess
from pathlib import Path
import osascript
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent

ASSETS = BASE_DIR / "assets"
MODELS = BASE_DIR / "models"

video_path = ASSETS / "ronnie_video.mp4"
model_path = str(MODELS / "face_landmarker_v2_with_blendshapes.task")


def play_video(video_path, start_time=1.0):
    script = f'''
    tell application "QuickTime Player"
        activate
        set doc to open POSIX file "{video_path}"
        
        tell doc
            set current time to {start_time}
            play
            set presenting to false
            tell front window
            end tell

        end tell
    end tell
    '''
    subprocess.run(["osascript", "-e", script])
    
 
def close_video(video_path):
    video_name = video_path.name
    script = f'''
    tell application "QuickTime Player"
        repeat with d in documents
            try
                if (name of d) is "{video_name}" then
                    stop d
                    close d saving no
                end if
            end try
        end repeat
    end tell
    '''
    subprocess.run(["osascript", "-e", script]) 


base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
)

def main():
    timer = 1.0
    looking_down_threshold = 0.35
    debounce_threshold = 0.45
    
    
    
    if not video_path.exists():
        print(f"Video file not found: {video_path}")
        return
    
    ronnie = None
    video_playing = False

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            
            _, frame = cap.read()
            if not _:
                print("Failed to open camera")
                break
    
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            

            
            if result.face_landmarks:
                face = result.face_landmarks[0]

                left = [face[145], face[159]]
                for landmark_point in left:
                    x = int(landmark_point.x * w)
                    y = int(landmark_point.y * h)

                right = [face[374], face[386]]
                for landmark_point in right:
                        x = int(landmark_point.x * w)
                        y = int(landmark_point.y * h)
                    
                
                lx = int((left[0].x + left[1].x) / 2 * w)
                ly = int((left[0].y + left[1].y) / 2 * h)

                rx = int((right[0].x + right[1].x) / 2 * w)
                ry = int((right[0].y + right[1].y) / 2 * h)

                box = 50

                cv2.rectangle(frame, (lx - box, ly - box), (lx + box, ly + box), (10, 255, 0), 2)
                cv2.rectangle(frame, (rx - box, ry - box), (rx + box, ry + box), (10, 255, 0), 2)
                

                l_iris = face[468]
                r_iris = face[473]
                
                l_ratio = (l_iris.y  - left[1].y)  / (left[0].y  - left[1].y  + 1e-6)
                r_ratio = (r_iris.y - right[1].y) / (right[0].y - right[1].y + 1e-6)

                avg_ratio = (l_ratio + r_ratio) / 2.0
                
                current = time.time()
                
                if video_playing: 
                    is_looking_down = avg_ratio < debounce_threshold 
                else: 
                    is_looking_down = avg_ratio < looking_down_threshold
                    
                if is_looking_down:
                    if ronnie is None:
                        ronnie = current

                    if (current - ronnie) >= timer and not video_playing:
                        play_video(video_path)
                        video_playing = True
                else:
                    ronnie = None
                    if video_playing:
                        close_video(video_path)
                        video_playing = False
        
            
            cv2.imshow("Camera", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
    cap.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()