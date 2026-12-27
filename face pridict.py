
import cv2
import matplotlib.pyplot as plt

#1. Import the image and cascade classifier given in the folder.

#import the image
image_path = 'group.jpg'

#import the cascade classifier
cascade_path = 'haarcascade_frontalface_default.xml'

#2. Perform the steps-

#A. Read the image.
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found!")

#B. Convert BGR image to greyscale image.
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.imshow(gray_image, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')
plt.show()

#C. See the pixel values where the faces are located.
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise FileNotFoundError("Cascade classifier not found!")

faces = face_cascade.detectMultiScale(
    gray_image,
    scaleFactor=1.1,
    minNeighbors=5
)

print("Detected faces:", len(faces))

#D. Then, Draw the rectangle on the detected faces.
for (x, y, w, h) in faces:
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (255, 0, 0),
        2
    )

#E. Show the image using .imshow().
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Detected Faces')
plt.axis('off')
plt.show()

#5. Write a comment at the end about the Image.
# The image shows the detected faces highlighted with rectangles.
 