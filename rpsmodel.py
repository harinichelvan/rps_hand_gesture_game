import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
mp_hands=mp.solutions.hands
capture_hands=mp_hands.Hands()
drawing_utils=mp.solutions.drawing_utils

Data_directory="rps_dataset/"
classes=["0", "1", "2"]
Datagen=ImageDataGenerator(rescale=1./255,
                           validation_split=0.2,
                           rotation_range=20,
                           width_shift_range=0.2,
                           height_shift_range=0.2,
                           zoom_range=0.2,
                           horizontal_flip=True
                           )
train_generator=Datagen.flow_from_directory(
    Data_directory,
    target_size=(224,224),
    batch_size=32,
    class_mode='sparse',
    subset='training'
)
validation_generator=Datagen.flow_from_directory(
    Data_directory,
    target_size=(224,224),
    batch_size=32,
    class_mode='sparse',
    subset='validation'
)
base_model=tf.keras.applications.MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)
base_model.trainable=False
model=tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dense(3,activation='softmax')
])
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
model.fit(train_generator,validation_data=validation_generator,epochs=6)
model.save("rps_model.h5")
model=load_model("rps_model.h5")
 


text="show hand"
video=cv2.VideoCapture(0)
while True:
    success,frame=video.read()
    if not success:
        break
    frame=cv2.flip(frame,1)
    image_height, image_width, _ = frame.shape
    rgb_image=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=capture_hands.process(rgb_image)
    all_hands=results.multi_hand_landmarks
    if all_hands:
        for hand in all_hands:
            x_cords=[lm.x for lm in hand.landmark]         #x_min = left-most point of the hand  ,x_max = right-most point of the hand  ,y_min = top-most point of the hand  ,y_max = bottom-most point of the hand
                                                           #coordinates of the left-top and right-bottom corners of the rectangle
            y_cords=[lm.y for lm in hand.landmark]
            min_x=int(min(x_cords)*image_width)
            max_x=int(max(x_cords)*image_width)
            min_y=int(min(y_cords)*image_height)
            max_y=int(max(y_cords)*image_height)
            cv2.rectangle(frame,(min_x-20,min_y-20),(max_x+20,max_y+20),(255,0,255),2)
            x1 = max(0, min_x - 20)
            y1 = max(0, min_y - 20)
            x2 = min(image_width,  max_x + 20)
            y2 = min(image_height, max_y + 20)
            cropped_image = rgb_image[y1:y2, x1:x2]

        
            img=cv2.resize(cropped_image,(224,224))
            img=img/255.0
            img=np.expand_dims(img,axis=0)
            predictions=model.predict(img)
            class_index=np.argmax(predictions[0])
            if class_index==0:
              text="PAPER"
            elif class_index==1:
              text="ROCK"
            else:
              text="SCISSORS"        
    cv2.putText(frame,text,(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imshow("Rock Paper Scissors",frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break    
video.release()
cv2.destroyAllWindows()

    