import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
import numpy as np
model=load_model('animals.keras')
st.title("Animals Classifier")
st.info("**Note:** This model is trained from scratch to classify different animals.")
st.divider()
image=st.file_uploader("Upload File:",type=['jpg','png','jpeg'])
def classify(image):
  img=Image.open(image).resize((256,256))
  img=np.array(img)
  img=img/255
  pred=model.predict(img.reshape(1,256,256,3))
  pred=np.argmax(pred)
  return pred        
if image:
  st.image(image,width=200,caption="Uploaded Image")
  container=st.container()
  result=classify(image)
  container.success("Prediction: "+str(result))