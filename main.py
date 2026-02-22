import cv2
from ultralytics import YOLO

image_path = "test_images/bos_gsw.png"
image = cv2.imread(image_path)

model = YOLO("yolov8n.pt")  

results = model(image)

for box in results[0].boxes:
    if int(box.cls) == 0:  
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

cv2.imshow("People Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()