import cv2
import numpy as np
from matplotlib import pyplot as plt

# Function returning the mean and covariance matrix of an image
def MeanCovMatrix(x):
  r=np.reshape(np.matrix.flatten(x[:,:,0]),(1,-1))
  g=np.reshape(np.matrix.flatten(x[:,:,1]),(1,-1))
  b=np.reshape(np.matrix.flatten(x[:,:,2]),(1,-1))
  A=np.concatenate((r,g,b),axis=0)
  mat=np.cov(A)
  mean=np.mean(A,axis=1)
  return mean,mat

def numPixel(x):
  return x.shape[0]*x.shape[1]

def exponential_operator(x,r):
  lookUpTable = np.empty((1,256), np.uint8)
  for i in range(256):
    lookUpTable[0,i] = np.clip(pow(i / 255.0,r) * 255.0, 0, 255)
  res = cv2.LUT(x, lookUpTable)
  return res

# Function creating a binarized mask of the input image
def BinMask(x):
  Th,Im_th = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
  Ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
  Erosion = cv2.erode(Im_th,Ker,iterations = 3)
  return Erosion

# Returns the Mahalanobis distance for a given point
def MahalanobisDist(x,mean,invMat):
  x_min_mean=x-mean
  left_element=np.dot(x_min_mean,invMat)
  mahal_dist=np.dot(left_element,x_min_mean.T)
  return mahal_dist

# Return an image containing for each pixel:
# - 0 if that pixel belongs to the value
# - the value of the Mahalanobis distance calculated for that pixel otherwise
def MahalanobisImage(x,Mask,mean,invMat):
  NROWS,NCOLS = x.shape[:2]
  I=Mask.copy()
  for i in range(NROWS-1):
      for j in range(NCOLS-1):
          if (Mask[i,j]>0):
              I[i,j]=MahalanobisDist(x[i,j],mean,invMat)
          else:
              I[i,j]=0
  return I

### MAIN ###

imgC4= cv2.imread('C1_000004.png')
imgC5= cv2.imread('C1_000005.png')
imgGS4=cv2.imread('C0_000004.png', cv2.IMREAD_GRAYSCALE)
imgGS5=cv2.imread('C0_000005.png', cv2.IMREAD_GRAYSCALE)
imgCOL4=cv2.cvtColor(imgC4,cv2.COLOR_BGR2RGB)
imgCOL5=cv2.cvtColor(imgC5,cv2.COLOR_BGR2RGB)

# Median filter used to filter out the brown dots in the apples, that can be thought of as outliers,
# without blurring the image.
d=7
median4 = cv2.medianBlur(imgCOL4,d)
median5 = cv2.medianBlur(imgCOL5,d)

fig, axs = plt.subplots(1,2, constrained_layout=True)
axs[0].imshow(median4)
axs[0].set_title('Median__1')
axs[1].imshow(median5)
axs[1].set_title('Median_2')
plt.show()

# Binarize the image into a foreground and background area
r=0.3
imgG4=exponential_operator(imgGS4,r)
imgG5=exponential_operator(imgGS5,r)
apple4 = BinMask(imgG4.astype(np.uint8))
apple5 = BinMask(imgG5.astype(np.uint8))

# Define the regions of interest, to be used for the calculation of the mean and covariance matrix for the
# two apple colors
roi4=median4[60:150,55:190]
roi5_0=median5[41:55,33:70]
roi5_1=median5[160:200,145:175]
roi5_2=median5[193:218,82:146]

median44=median4.copy()
median55=median5.copy()
cv2.rectangle(median44, (55, 60), (190, 150), (255,0,0), 2)
cv2.rectangle(median55, (33, 41), (70, 55), (255,0,0), 2)
cv2.rectangle(median55, (148, 160), (175, 200), (255,0,0), 2)
cv2.rectangle(median55, (82, 195), (146, 218), (255,0,0), 2)

fig, axs = plt.subplots(1,2, constrained_layout=True)
axs[0].imshow(median44)
axs[0].set_title('RoI__1')
axs[1].imshow(median55)
axs[1].set_title('RoI_2')
plt.show()

# Calculate mean and covariance matrix for the RoI of the two images
mean4,covMat4=MeanCovMatrix(roi4)
mean5_0,covMat5_0=MeanCovMatrix(roi5_0)
mean5_1,covMat5_1=MeanCovMatrix(roi5_1)
mean5_2,covMat5_2=MeanCovMatrix(roi5_2)
N_Pixel5=numPixel(roi5_0)+numPixel(roi5_1)+numPixel(roi5_2)
mean5=((mean5_0)*numPixel(roi5_0)+(mean5_1)*numPixel(roi5_1)+(mean5_2)*numPixel(roi5_2))/(N_Pixel5)
covMat5=((covMat5_0)*numPixel(roi5_0)+(covMat5_1)*numPixel(roi5_1)+(covMat5_2)*numPixel(roi5_2))/(N_Pixel5)
invCovMat4=np.linalg.inv(covMat4)
invCovMat5=np.linalg.inv(covMat5)

# Call the funcion MahalanobisImage that, given the image, its mask and the mean and covarianco of the 
# Region of Interest, returns a matrix with the mahalanobis distance of each point, 
# if it belongs to the apple, and 0 if background.
Dist4=MahalanobisImage(median4,apple4,mean4,invCovMat4)
Dist5=MahalanobisImage(median5,apple5,mean5,invCovMat5)

fig, axs = plt.subplots(1,2, constrained_layout=True)
axs[0].imshow(Dist4,cmap='gray',vmin=0,vmax=255)
axs[0].set_title('Mahalanobis_1')
axs[1].imshow(Dist5,cmap='gray',vmin=0,vmax=255)
axs[1].set_title('Mahalanobis_2')
plt.show()

# Threshold the matrix of distances, to obtain only the points with a Mahalanobis distance higher than 100.
Tresh=100
sz,reddishBrown4 = cv2.threshold(Dist4,Tresh,255,cv2.THRESH_BINARY)
sz,reddishBrown5 = cv2.threshold(Dist5,Tresh,255,cv2.THRESH_BINARY)

# Close the areas with a circular kernel of diameter 12, in order to obtain a clearer representation of them
Ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(12,12))
closing4 = cv2.morphologyEx(reddishBrown4, cv2.MORPH_CLOSE, Ker)
closing5 = cv2.morphologyEx(reddishBrown5, cv2.MORPH_CLOSE, Ker)

fig, axs = plt.subplots(1,2, constrained_layout=True)
axs[0].imshow(closing4,cmap='gray',vmin=0,vmax=255)
axs[0].set_title('Russet_1')
axs[1].imshow(closing5,cmap='gray',vmin=0,vmax=255)
axs[1].set_title('Russet_2')
plt.show()








