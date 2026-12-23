import cv2
import numpy as np
from matplotlib import pyplot as plt

# Because the saturation value is almost constant along the image, to simplify the computation we can
# not consider it in the calculation of the covariance matrix and the Mahalanobis distance
def MeancovMatrix(x,m):
  m=np.reshape(np.matrix.flatten(m),(1,-1))  
  r=np.reshape(np.matrix.flatten(x[:,:,0]),(1,-1))
  Rnew=r[np.nonzero(m)]
  b=np.reshape(np.matrix.flatten(x[:,:,2]),(1,-1))
  Bnew=b[np.nonzero(m)]
  A=np.vstack((Rnew,Bnew))
  mat=np.cov(A)
  mean=np.mean(A,axis=1)
  return mean,mat

def linear_stretching(img, max_value, min_value):
  img[img<min_value] = min_value
  # Because I want to create a mask for the RoI of each image, give to background pixels a Huee value of 12, 
  # that corresponds to the color brown that I don't want to consider in the RoI
  img[img>max_value] = 12
  linear_stretched_img = 179./(max_value-min_value)*(img-min_value)
  return linear_stretched_img

def exponential_operatorCol(x, r):
  lookUpTable = np.empty((1,256), np.uint8)
  for i in range(256):
    lookUpTable[0,i] = np.clip(pow(i / 255.0,r) * 255.0, 0, 255)
  res = cv2.LUT(x, lookUpTable)
  return res

def exponential_operator(x, r):
  exp_img = ((x/255)**r) *255
  return exp_img

# Binarize the image into a background and foreground region, by thresholding using Otsu, then eroding 
# to avoid considering the shadows in the edges of the apples
def BinMask(x):
  th,im_th = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
  kernel = np.ones((5,5),np.uint8)
  ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
  erosion = cv2.erode(im_th,ker,iterations = 2)
  return erosion

# Returns the Mahalanobis distance for a given point
def MahalanobisDist(x,mean,inv_covMat):
  x_min_mean=x-mean
  rt=np.dot(inv_covMat,x_min_mean)
  mahal_dist=np.dot(x_min_mean.T,rt)
  return mahal_dist

# Return an image containing for each pixel:
# - 0 if that pixel belongs to the value
# - the value of the Mahalanobis distance calculated for that pixel otherwise
def MahalanobisImage(x,Mask,RoI):
  NROWS=x.shape[0]
  NCOLS=x.shape[1]
  mean,covMat=MeancovMatrix(x,RoI)
  inv_covmat=np.linalg.inv(covMat)
  I=Mask.copy()
  for i in range(NROWS-1):
      for j in range(NCOLS-1):
          if (Mask[i,j]>0):
              xv=np.array([x[i,j,0],x[i,j,2]])
              I[i,j]=MahalanobisDist(xv,mean,inv_covmat)
          else:
              I[i,j]=0
  return I

### MAIN ###

imgC4= cv2.imread('C1_000004.png')
imgC5= cv2.imread('C1_000005.png')
imgP1= cv2.imread('CP_1.png')
imgP2= cv2.imread('CP_2.png')
imgGS4=cv2.imread('C0_000004.png', cv2.IMREAD_GRAYSCALE)
imgGS5=cv2.imread('C0_000005.png', cv2.IMREAD_GRAYSCALE)
imgGSP1 = cv2.cvtColor(imgP1, cv2.COLOR_BGR2GRAY)
imgGSP2 = cv2.cvtColor(imgP2, cv2.COLOR_BGR2GRAY)

imgCOL4=cv2.cvtColor(imgC4,cv2.COLOR_BGR2RGB)
imgCOL5=cv2.cvtColor(imgC5,cv2.COLOR_BGR2RGB)
imgCOLP1=cv2.cvtColor(imgP1,cv2.COLOR_BGR2RGB)
imgCOLP2=cv2.cvtColor(imgP2,cv2.COLOR_BGR2RGB)

# Median filter used to filter out the brown dots in the apples, that can be thought of as outliers,
# without blurring the image.
d=7
median_4 = cv2.medianBlur(imgCOL4,d)
median_5 = cv2.medianBlur(imgCOL5,d)
median_P1 = cv2.medianBlur(imgCOLP1,d)
median_P2 = cv2.medianBlur(imgCOLP2,d)

fig, axs = plt.subplots(1,4, constrained_layout=True)
axs[0].imshow(median_4)
axs[0].set_title('Median_1')
axs[1].imshow(median_5)
axs[1].set_title('Median_2')
axs[2].imshow(median_P1)
axs[2].set_title('Median_3')
axs[3].imshow(median_P2)
axs[3].set_title('Median_4')
plt.show()

# Transform the image in the Hue Saturation Value color space, where it's easier to recognize the brown areas
imgHSV_4=cv2.cvtColor(median_4,cv2.COLOR_RGB2HSV)
imgHSV_5=cv2.cvtColor(median_5,cv2.COLOR_RGB2HSV)
imgHSV_P1=cv2.cvtColor(median_P1,cv2.COLOR_RGB2HSV)
imgHSV_P2=cv2.cvtColor(median_P2,cv2.COLOR_RGB2HSV)
imgstr_4=imgHSV_4.copy()
imgstr_5=imgHSV_5.copy()
imgstr_P1=imgHSV_P1.copy()
imgstr_P2=imgHSV_P2.copy()

plt.subplot(1,4,1)
plt.imshow(imgHSV_4[:,:,0],cmap='gray',vmin=0,vmax=255)
plt.subplot(1,4,2)
plt.imshow(imgHSV_5[:,:,0],cmap='gray',vmin=0,vmax=255)
plt.subplot(1,4,3)
plt.imshow(imgHSV_P1[:,:,0],cmap='gray',vmin=0,vmax=255)
plt.subplot(1,4,4)
plt.imshow(imgHSV_P2[:,:,0],cmap='gray',vmin=0,vmax=255)
plt.show()

# Exponential operator applied to the images, in order to stretch the intensity dynamics of darker areas, that
# are the ones we want to identify
r=0.3
imgExp_4=exponential_operator(imgGS4,r)
imgExp_5=exponential_operator(imgGS5,r)
imgExp_P1=exponential_operator(imgGSP1,r)
imgExp_P2=exponential_operator(imgGSP2,r)

# Binarize the image into a foreground and background area
mask_4 = BinMask(imgExp_4.astype(np.uint8))
mask_5 = BinMask(imgExp_5.astype(np.uint8))
mask_P1 = BinMask(imgExp_P1.astype(np.uint8))
mask_P2 = BinMask(imgExp_P2.astype(np.uint8))

# To enhance the different between the two areas stretch the Hue values, that range only from 6 to 30.
min_value=6
max_value=30
imgstr_4[:,:,0]=linear_stretching(imgHSV_4[:,:,0],max_value,min_value)
imgstr_5[:,:,0]=linear_stretching(imgHSV_5[:,:,0],max_value,min_value)
imgstr_P1[:,:,0]=linear_stretching(imgHSV_P1[:,:,0],max_value,min_value)
imgstr_P2[:,:,0]=linear_stretching(imgHSV_P2[:,:,0],max_value,min_value)

plt.hist(imgHSV_P1[:,:,0].ravel(),179,[0,179]); plt.show()
plt.show()
plt.hist(imgstr_P1[:,:,0].ravel(),179,[0,179]); plt.show()
plt.show()

# Threshold the image to obtain the Region of Interest, that will be used to estimate the reference colour.
# Because I've assigned to the backgroung a brown colour, both it and the brown areas will not be included
# in the Region of Interest.
th4_c,RoI_4 = cv2.threshold(imgstr_4[:,:,0], 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
th5_c,RoI_5 = cv2.threshold(imgstr_5[:,:,0], 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
thP_c,RoI_P1 = cv2.threshold(imgstr_P1[:,:,0], 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
thP_c,RoI_P2 = cv2.threshold(imgstr_P2[:,:,0], 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

fig, axs = plt.subplots(1,4, constrained_layout=True)
axs[0].imshow(RoI_4,cmap='gray',vmin=0,vmax=255)
axs[0].set_title('RoI_1')
axs[1].imshow(RoI_5,cmap='gray',vmin=0,vmax=255)
axs[1].set_title('RoI_2')
axs[2].imshow(RoI_P1,cmap='gray',vmin=0,vmax=255)
axs[2].set_title('RoI_3')
axs[3].imshow(RoI_P2,cmap='gray',vmin=0,vmax=255)
axs[3].set_title('RoI_4')
plt.show()

# Call the funcion MahalanobisImage that, given the HSV image, its mask and the Region of Interest, returns
# a matrix with the mahalanobis distance of each point, if it belongs to the apple, and 0 if background.
Dist_4=MahalanobisImage(imgstr_4,mask_4,RoI_4)
Dist_5=MahalanobisImage(imgstr_5,mask_5,RoI_5)
Dist_P1=MahalanobisImage(imgstr_P1,mask_P1,RoI_P1)
Dist_P2=MahalanobisImage(imgstr_P2,mask_P2,RoI_P2)

plt.subplot(1,4,1)
plt.imshow(Dist_4,cmap='gray',vmin=0,vmax=100)
plt.subplot(1,4,2)
plt.imshow(Dist_5,cmap='gray',vmin=0,vmax=100)
plt.subplot(1,4,3)
plt.imshow(Dist_P1,cmap='gray',vmin=0,vmax=100)
plt.subplot(1,4,4)
plt.imshow(Dist_P2,cmap='gray',vmin=0,vmax=100)
plt.show()

# Threshold the matrix of distances, to obtain only the points with a Mahalanobis distance higher than 11.
Tresh=11
s4, russet_4 = cv2.threshold(Dist_4,Tresh,255,cv2.THRESH_BINARY)
s5, russet_5 = cv2.threshold(Dist_5,Tresh,255,cv2.THRESH_BINARY)
sp1, russet_P1 = cv2.threshold(Dist_P1,Tresh,255,cv2.THRESH_BINARY)
sp2, russet_P2 = cv2.threshold(Dist_P2,Tresh,255,cv2.THRESH_BINARY)

# Close the areas with a circular kernel of diameter 12, in order to obtain a clearer representation of them
MajAx=12
MinAx=12
Ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(MajAx,MinAx))
closing_1 = cv2.morphologyEx(russet_4, cv2.MORPH_CLOSE, Ker)
closing_2 = cv2.morphologyEx(russet_5, cv2.MORPH_CLOSE, Ker)
closing_P1 = cv2.morphologyEx(russet_P1, cv2.MORPH_CLOSE, Ker)
closing_P2 = cv2.morphologyEx(russet_P2, cv2.MORPH_CLOSE, Ker)

fig, axs = plt.subplots(1,4, constrained_layout=True)
axs[0].imshow(closing_1,cmap='gray',vmin=0,vmax=255)
axs[0].set_title('Russet_1')
axs[1].imshow(closing_2,cmap='gray',vmin=0,vmax=255)
axs[1].set_title('Russet_2')
axs[2].imshow(closing_P1,cmap='gray',vmin=0,vmax=255)
axs[2].set_title('Russet_3')
axs[3].imshow(closing_P2,cmap='gray',vmin=0,vmax=255)
axs[3].set_title('Russet_4')
plt.show()