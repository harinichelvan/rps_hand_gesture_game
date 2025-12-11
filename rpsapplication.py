import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from tensorflow.keras.models import load_model
import random 
import time
import tkinter as tk
import pyttsx3
import threading

def speak(text):
    def _speak():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_speak).start()

engine = pyttsx3.init()
delay=5
winner=""
prediction_locked=True
round_locked=True
round_results=[]

mp_hands=mp.solutions.hands
capture_hands=mp_hands.Hands()
model=load_model("rps_model.h5")

text="show hand"
computer_choice="waiting..."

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


    if prediction_locked:
        if all_hands:
            for hand in all_hands:
                mp.solutions.drawing_utils.draw_landmarks(frame,hand,mp_hands.HAND_CONNECTIONS)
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
                img=img.astype(np.float32)/255.0
                img=np.expand_dims(img,axis=0)
                
                predictions=model.predict(img)
                class_index=np.argmax(predictions[0])
                if class_index==0:
                  text="PAPER"
                elif class_index==1:
                  text="ROCK"
                else:
                   text="SCISSORS"        
        
                computer_choice=random.choice(["ROCK","PAPER","SCISSORS"])
                cv2.putText(frame,"COMPUTER: " + computer_choice,(400,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
                if computer_choice==text:
                    winner="tie"
                elif (computer_choice=="ROCK" and text=="PAPER"):
                    winner="YOU"
                elif (computer_choice=="PAPER" and text=="SCISSORS"):        
                    winner="YOU"
                elif (computer_choice=="SCISSORS" and text=="ROCK"):    
                    winner="YOU"
                elif(computer_choice=="ROCK" and text=="SCISSORS"):
                    winner="COMPUTER"
                elif(computer_choice=="PAPER" and text=="ROCK"):
                    winner="COMPUTER"
                elif(computer_choice=="SCISSORS" and text=="PAPER"):    
                    winner="COMPUTER"
                else:
                    winner=""    
                prediction_locked=False
                
                round_end_time=time.time() 
                if round_locked:
                    if winner!="":
                        round_results.append(winner.upper())
                        round_locked=True
                    else:
                        round_locked=False   
                        
                    

    cv2.putText(frame,"COMPUTER: "+computer_choice, (frame.shape[1] - 350, 50),cv2.FONT_HERSHEY_SIMPLEX,1,(200,0,0),2)     
    cv2.putText(frame,"YOU: " + text,(20,50),cv2.FONT_HERSHEY_SIMPLEX,1,(200,0,0),2)       
    cv2.putText(frame,"WINNER: " + winner,(frame.shape[1] // 2 - 150, frame.shape[0] - 40),cv2.FONT_HERSHEY_SIMPLEX,1,(200,0,0),2)


    if not prediction_locked :
    
        if time.time()-round_end_time > delay:
            prediction_locked=True
            text="show hand"
            computer_choice="waiting..."
            winner=""
    

    cv2.imshow("Rock Paper Scissors",frame)

    if cv2.waitKey(1) & 0xFF==ord('q'):
        break    
video.release()
cv2.destroyAllWindows()
you_wins = int(round_results.count("YOU"))
computer_wins = int(round_results.count("COMPUTER"))
ties = int(round_results.count("TIE"))
if you_wins > computer_wins:
    overall = "YOU"
elif computer_wins > you_wins:
    overall = "COMPUTER"
else:
    overall = "TIE"

root=tk.Tk()
root.title("Game Results")
root.geometry("400x200")
overall_message="Game Over, the overall winner is " + overall
speak(overall_message)
tk.Label(root, text="GAME RESULTS" ,font =("Arial",20,"bold")).pack(pady=10)
tk.Label(root, text=f"You won: {you_wins}", font=("Arial", 14)).pack()
tk.Label(root, text=f"Computer won: {computer_wins}", font=("Arial", 14)).pack()
tk.Label(root, text=f"Ties: {ties}", font=("Arial", 14)).pack()
tk.Label(root, text=f"OVERALL WINNER: {overall}", font=("Arial", 16, "bold"), fg="red").pack(pady=10)
root.mainloop()
