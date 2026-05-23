from django.shortcuts import render, redirect
from django.urls import reverse_lazy
from django.contrib.auth.views import LoginView, PasswordResetView, PasswordChangeView
from django.contrib import messages
from django.contrib.messages.views import SuccessMessageMixin
from django.views import View
from django.contrib.auth.decorators import login_required 
from django.contrib.auth import logout as auth_logout
import numpy as np
import joblib
from .forms import RegisterForm, LoginForm, UpdateUserForm, UpdateProfileForm




def home(request):
    return render(request, 'users/home.html')

@login_required(login_url='users-register')


def index(request):
    return render(request, 'app/index.html')

class RegisterView(View):
    form_class = RegisterForm
    initial = {'key': 'value'}
    template_name = 'users/register.html'

    def dispatch(self, request, *args, **kwargs):
        # will redirect to the home page if a user tries to access the register page while logged in
        if request.user.is_authenticated:
            return redirect(to='/')

        # else process dispatch as it otherwise normally would
        return super(RegisterView, self).dispatch(request, *args, **kwargs)

    def get(self, request, *args, **kwargs):
        form = self.form_class(initial=self.initial)
        return render(request, self.template_name, {'form': form})

    def post(self, request, *args, **kwargs):
        form = self.form_class(request.POST)

        if form.is_valid():
            form.save()

            username = form.cleaned_data.get('username')
            messages.success(request, f'Account created for {username}')

            return redirect(to='login')

        return render(request, self.template_name, {'form': form})


# Class based view that extends from the built in login view to add a remember me functionality

class CustomLoginView(LoginView):
    form_class = LoginForm

    def form_valid(self, form):
        remember_me = form.cleaned_data.get('remember_me')

        if not remember_me:
            # set session expiry to 0 seconds. So it will automatically close the session after the browser is closed.
            self.request.session.set_expiry(0)

            # Set session as modified to force data updates/cookie to be saved.
            self.request.session.modified = True

        # else browser session will be as long as the session cookie time "SESSION_COOKIE_AGE" defined in settings.py
        return super(CustomLoginView, self).form_valid(form)


class ResetPasswordView(SuccessMessageMixin, PasswordResetView):
    template_name = 'users/password_reset.html'
    email_template_name = 'users/password_reset_email.html'
    subject_template_name = 'users/password_reset_subject'
    success_message = "We've emailed you instructions for setting your password, " \
                      "if an account exists with the email you entered. You should receive them shortly." \
                      " If you don't receive an email, " \
                      "please make sure you've entered the address you registered with, and check your spam folder."
    success_url = reverse_lazy('users-home')


class ChangePasswordView(SuccessMessageMixin, PasswordChangeView):
    template_name = 'users/change_password.html'
    success_message = "Successfully Changed Your Password"
    success_url = reverse_lazy('users-home')


@login_required
def profile(request):
    if request.method == 'POST':
        user_form = UpdateUserForm(request.POST, instance=request.user)
        profile_form = UpdateProfileForm(request.POST, request.FILES, instance=request.user.profile)

        if user_form.is_valid() and profile_form.is_valid():
            user_form.save()
            profile_form.save()
            messages.success(request, 'Your profile is updated successfully')
            return redirect(to='users-profile')
    else:
        user_form = UpdateUserForm(instance=request.user)
        profile_form = UpdateProfileForm(instance=request.user.profile)

    return render(request, 'users/profile.html', {'user_form': user_form, 'profile_form': profile_form})

 


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO
from django.shortcuts import render




def Report(request):
    return render(request,'app/Report.html')





# def Database(request):
#     model = UserPredictModel1.objects.all()
#     return render(request, 'app/Database.html', {'model': model})




def logout_view(request):  
    auth_logout(request)
    return redirect('/')




import pyttsx3
import math
from django.shortcuts import render







import pyttsx3
import math
from django.shortcuts import render

import cv2
import numpy as np


import pygame
def Deploy_9(request):
    from .models import GestureDetection
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from cvzone.HandTrackingModule import HandDetector
    from cvzone.ClassificationModule import Classifier
    from .models import GestureDetection
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from cvzone.HandTrackingModule import HandDetector
    from cvzone.ClassificationModule import Classifier
    from tensorflow.keras.models import load_model, model_from_json
    from tensorflow.keras.preprocessing.image import img_to_array
    import cvlib as cv
    import time
    import copy
    import math
    import pyttsx3
    from .models import GestureDetection
    from cvzone.HandTrackingModule import HandDetector  # Assuming you have this imported
    from cvzone.ClassificationModule import Classifier  # Assuming you have this imported
    from django.utils import timezone
    if request.method == "POST":
        # Load the emotion detection model
        face_classifier = cv2.CascadeClassifier(r"users/models/haarcascade_frontalface_default.xml")

        model_json_file = "users/models/model.json"
        model_weights_file = "users/models/Latest_Model.h5"
        with open(model_json_file, "r") as json_file:
            loaded_model_json = json_file.read()
            emotion_classifier = model_from_json(loaded_model_json)
            emotion_classifier.load_weights(model_weights_file)

        # Load the gender detection model
        gender_model = load_model('users/models/gender_detection.model')
        classes = ['man', 'woman']

        # Load the age detection model
        faceProto = "users/models/opencv_face_detector.pbtxt"
        faceModel = "users/models/opencv_face_detector_uint8.pb"
        ageProto = "users/models/age_deploy.prototxt"
        ageModel = "users/models/age_net.caffemodel"
        MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
        ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
        ageNet = cv2.dnn.readNet(ageModel, ageProto)
        faceNet = cv2.dnn.readNet(faceModel, faceProto)

        # Initialize webcam
        cap = cv2.VideoCapture(0)
        detector = HandDetector(maxHands=1)
        classifier = Classifier("users/keras_model.h5")

        offset = 20
        imgSize = 300

        labels = ["Callme", "Ok", "Rock", "Thumbs Down", "Thumbs Up"]
        engine = pyttsx3.init()
        s1 = 0
        gesture_sentences = {
            "Callme": "This is the 'Call Me' gesture, commonly used to ask someone to call you.",
            "Ok": "OK Gesture Detected, Switching to age, gender, emotion frame.",
            "Rock": "This is the 'Rock' gesture, used as a symbol of rock music or to represent strength.",
            "Thumbs Down": "This is the 'Thumbs Down' gesture, used to indicate disapproval or rejection.",
            "Thumbs Up": "This is the 'Thumbs Up' gesture, used to show approval or agreement."
        }
        display_frame = "gesture"  # Default frame is gesture detection frame

        def getFaceBox(net, frame, conf_threshold=0.7):
            frameOpencvDnn = frame.copy()
            frameHeight = frameOpencvDnn.shape[0]
            frameWidth = frameOpencvDnn.shape[1]
            blob = cv2.dnn.blobFromImage(frameOpencvDnn, 1.0, (300, 300), [104, 117, 123], True, False)

            net.setInput(blob)
            detections = net.forward()
            bboxes = []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > conf_threshold:
                    x1 = int(detections[0, 0, i, 3] * frameWidth)
                    y1 = int(detections[0, 0, i, 4] * frameHeight)
                    x2 = int(detections[0, 0, i, 5] * frameWidth)
                    y2 = int(detections[0, 0, i, 6] * frameHeight)
                    bboxes.append([x1, y1, x2, y2])
                    cv2.rectangle(frameOpencvDnn, (x1, y1), (x2, y2), (0, 255, 0), int(round(frameHeight / 150)), 8)
            return frameOpencvDnn, bboxes

        while True:
            ret, frame = cap.read()
            img = copy.deepcopy(frame)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Detect faces using OpenCV for age, gender, and emotion detection
            faces = face_classifier.detectMultiScale(gray, 1.3, 5)

            # Detect faces using cvlib for gender detection
            face, confidence = cv.detect_face(frame)

            if display_frame == "gesture":  # Detect gestures and handle OK sign to switch frame
                # Hand Gesture Detection
                hands, img = detector.findHands(frame)

                try:
                    if hands:
                        hand = hands[0]
                        x, y, w, h = hand['bbox']
                        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                        imgCrop = frame[y - offset:y + h + offset, x - offset:x + w + offset]

                        aspectRatio = h / w
                        if aspectRatio > 1:
                            k = imgSize / h
                            wCal = math.ceil(k * w)
                            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                            wGap = math.ceil((imgSize - wCal) / 2)
                            imgWhite[:, wGap:wCal + wGap] = imgResize
                            prediction, index = classifier.getPrediction(imgWhite, draw=False)
                            pygame.mixer.init()
                            
                            def play_audio(audio_file):
                                    pygame.mixer.music.load(audio_file)
                                    pygame.mixer.music.play()

                            if index == 0:  # "callme" gesture detected                              
                                s1 += 1
                                if s1 >= 5:
                                    print("This is the 'Call Me' gesture, commonly used to ask someone to call you.")
                                    a = 'This is the Call Me gesture, commonly used to ask someone to call you.'
                                    engine.say(a)
                                    engine.runAndWait()
                                    s1 = 0
                                    

                            elif index == 1:  # "OK" gesture detected
                                s1 += 1
                                if s1 >= 5:
                                    print("OK Gesture Detected, Switching to age, gender, emotion frame.")
                                    play_audio("E:/own/HAND SIGN/Deploy/alarm.mp3")
                                    display_frame = "age_gender_emotion"  # Switch to age, gender, emotion frame
                                    s1 = 0
                                    
                            elif index == 2:  # "rock" gesture detected                            
                                s1 += 1
                                if s1 >= 5:
                                    print("This is the 'Rock' gesture, used as a symbol of rock music or to represent strength.")
                                    a = 'This is the Rock gesture, used as a symbol of rock music or to represent strength.'
                                    engine.say(a)
                                    engine.runAndWait()
                                    s1 = 0
                                    
                            elif index == 3:  # "thumbs up" gesture detected                           
                                s1 += 1
                                if s1 >= 5:
                                    print("This is the 'Thumbs Down' gesture, used to indicate disapproval or rejection.")
                                    a = 'This is the Thumbs Down gesture, used to indicate disapproval or rejection.'
                                    engine.say(a)
                                    engine.runAndWait()
                                    s1 = 0
                                    
                            elif index == 4:  # Thumbs Up gesture detected
                                s1 += 1
                                if s1 >= 5:
                                    print("This is the 'Thumbs Up' gesture, used to show approval or agreement.")
                                    a = "This is the Thumbs Up gesture, used to show approval or agreement."
                                    engine.say(a)
                                    engine.runAndWait()

                                    # ✅ SWITCH FRAME (DO NOT RESET IT)
                                    cv2.destroyWindow("Gesture Detection")
                                    display_frame = "age_gender_emotion"

                                    s1 = 0

                                    
                        else:
                            k = imgSize / w
                            hCal = math.ceil(k * h)
                            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                            hGap = math.ceil((imgSize - hCal) / 2)
                            imgWhite[hGap:hCal + hGap, :] = imgResize
                            prediction, index = classifier.getPrediction(imgWhite, draw=False)

                        # Display the gesture label and the corresponding sentence
                        gesture_name = labels[index]
                        sentence = gesture_sentences.get(gesture_name, "Gesture not recognized.")
                        cv2.rectangle(img, (x - offset, y - offset - 50),
                                    (x - offset + 90, y - offset - 50 + 50), (255, 0, 255), cv2.FILLED)
                        cv2.putText(img, labels[index], (x, y - 26), cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
                        cv2.putText(img, sentence, (x, y + h + 10), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 255), 2)
                        cv2.rectangle(img, (x - offset, y - offset),
                                    (x + w + offset, y + h + offset), (255, 0, 255), 4)
                        
                        # Save the gesture and sentence to the database
                        GestureDetection.objects.create(
                            gesture_name=gesture_name,
                            sentence = sentence,
                            timestamp=timezone.now()
                        )

                except:
                    pass

                cv2.imshow("Gesture Detection", img)  # Show gesture frame

            elif display_frame == "age_gender_emotion":  # If OK gesture is detected, show age, gender, emotion
                
                
                for idx, f in enumerate(face):
                    (startX, startY) = f[0], f[1]
                    (endX, endY) = f[2], f[3]

                    # Draw rectangle over the face
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                    # Crop the face for both emotion and gender detection
                    face_crop = np.copy(frame[startY:endY, startX:endX])

                    if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                        continue

                    # Emotion Detection
                    roi = cv2.resize(face_crop, (48, 48))
                    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    roi = roi_gray[np.newaxis, :, :, np.newaxis]
                    pred = emotion_classifier.predict(roi)
                    emotion_idx = np.argmax(pred)
                    emotion_list = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
                    emotion = emotion_list[emotion_idx]

                    # Gender Detection
                    face_crop_resized = cv2.resize(face_crop, (96, 96))
                    face_crop_resized = face_crop_resized.astype("float32") / 255.0
                    face_crop_resized = img_to_array(face_crop_resized)
                    face_crop_resized = np.expand_dims(face_crop_resized, axis=0)
                    gender_conf = gender_model.predict(face_crop_resized)[0]
                    gender_idx = np.argmax(gender_conf)
                    gender = classes[gender_idx]

                    # Age Detection
                    face_resized = frame[max(0, startY - offset):min(endY + offset, frame.shape[0] - 1),
                                        max(0, startX - offset):min(endX + offset, frame.shape[1] - 1)]
                    blob = cv2.dnn.blobFromImage(face_resized, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
                    ageNet.setInput(blob)
                    agePreds = ageNet.forward()
                    age = ageList[agePreds[0].argmax()]

                    # Display emotion, gender, and age labels
                    emotion_text = "{}".format(emotion)
                    gender_text = "{}".format(gender)
                    age_text = "Age: {}".format(age)

                    Y = startY - 10 if startY - 10 > 10 else startY + 10
                    cv2.putText(frame, emotion_text, (startX, Y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    cv2.putText(frame, gender_text, (startX, Y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, age_text, (startX, Y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                cv2.imshow("Age, Gender, Emotion Detection", frame)  # Show age, gender, emotion frame
                

            # Press 'Q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        return render(request, 'app/9_Deploy.html')
    else:
        return render(request, 'app/9_Deploy.html')


from .models import GestureDetection

def Per_Database_10(request):
    models = GestureDetection.objects.all()
    return render(request, 'app/10_Per_Database.html', {'models':models})

import os
os.environ["SDL_AUDIODRIVER"] = "dummy"  

import pygame
pygame.mixer.init()
from django.shortcuts import render
from django.http import JsonResponse
import numpy as np
from Chatbot.processor import chatbot_response
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

@require_POST
@csrf_exempt
def chatbot_response_view(request):
    if request.method == 'POST':
        the_question = request.POST.get('question', '')

        response = chatbot_response(the_question)
        print(response)

        return JsonResponse({"response": response})
    else:
        
        return JsonResponse({"message": "This endpoint only accepts POST requests."})
 

               
def bott(request):
    return render(request, 'app/bott.html')