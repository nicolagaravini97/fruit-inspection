import cv2
import numpy as np
from matplotlib import pyplot as plt

BACKGROUND=0
FOREGROUND=255

# Function creating a binarized mask of the input image
def BinMask(x):
    Th,Im_th = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    Im_floodfill = Im_th.copy()
    NROWS,NCOLS = Im_th.shape[:2]
    Mask = np.zeros((NROWS+2, NCOLS+2), np.uint8)
    cv2.floodFill(Im_floodfill, Mask, (0,0), 255)
    Im_floodfill_inv = cv2.bitwise_not(Im_floodfill)
    # Combine the thresholded image with the inverted flood filled image using bitwise OR operation 
    # to obtain the final foreground mask with holes filled in.
    Im_out = Im_th | Im_floodfill_inv
    return Im_out

def ExponentialOperator(x,r):
    Exp_img = ((x/255)**r)*255
    return Exp_img

# Function returning the MER of the segment. First the image is thresholded, then on the contour of the 
# foregroud area the MER is computed
def FindMER(x):
    Icont=x.copy()
    ret, thresh = cv2.threshold(Icont, 127, 255, 0)
    im2, cnt, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rotrect = cv2.minAreaRect(cnt[0])
    Box = cv2.boxPoints(rotrect)
    Box = np.int0(Box)
    return Box

# Implementation of the modified two-scans algorithm, to segment the image containing the defect regions
def DefectSegmentation(x,y):
    NROWS,NCOLS = x.shape[:2]
    N_Label=0
    C=np.empty(200,dtype=np.int8)
    C[0]=BACKGROUND
    I=x.copy()

    for i in range(NROWS-1):               # First scan
        for j in range(NCOLS-1):
            if I[i,j] == FOREGROUND:
                Lp = I[i-1,j]
                Lq = I[i,j-1]
                if((Lp == BACKGROUND) & (Lq == BACKGROUND)):
                    N_Label=N_Label+1
                    Lx = N_Label
                    C[N_Label]=N_Label
                elif ((C[Lp] != C[Lq]) & (Lp != BACKGROUND) & (Lq != BACKGROUND)):
                    C_Lp=C[Lp]
                    for k in range(1,N_Label+1):
                        if(C[k]== C_Lp):
                            C[k]=C[Lq]        
                    Lx=Lq
                elif (Lq != BACKGROUND):
                    Lx = Lq
                elif (Lp != BACKGROUND):
                    Lx = Lp
                I[i,j] = Lx

    for i in range(NROWS-1):                # Second scan
        for j in range(NCOLS-1):
            if I[i,j] >BACKGROUND:
                I[i,j]=C[I[i,j]]
    CC=np.unique(C[1:N_Label+1])
    N_Blob=CC.shape[0]

    yCol = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
    for k in range(N_Blob):                 # Draw the minimum enclosing rectangle for each blob
        Imask=I.copy()
        Imask[I==CC[k]]=255
        Imask[I!=CC[k]]=0
        Box=FindMER(Imask)
        cv2.drawContours(yCol, [Box], 0, (0,0,255), 2)

    return yCol,N_Blob

### MAIN ###

imgGS1 = cv2.imread('C0_000001.png', cv2.IMREAD_GRAYSCALE)
imgGS2 = cv2.imread('C0_000002.png', cv2.IMREAD_GRAYSCALE)
imgGS3 = cv2.imread('C0_000003.png', cv2.IMREAD_GRAYSCALE)
imgPGS1 = cv2.imread('Prove1.png',cv2.IMREAD_GRAYSCALE)
imgPGS2 = cv2.imread('Prove2.png',cv2.IMREAD_GRAYSCALE)
imgPGS3 = cv2.imread('Prove3.png',cv2.IMREAD_GRAYSCALE)
imgPGS4 = cv2.imread('Prove4.png',cv2.IMREAD_GRAYSCALE)

# Pre-transformation of the additional images, in order to obtain a similar lighting condition with respect to
# the given ones
r0=0.25
imgMod_P1= ExponentialOperator(imgPGS1,r0)
imgMod_P2= ExponentialOperator(imgPGS2,r0)
imgMod_P3= ExponentialOperator(imgPGS3,r0)
imgMod_P4= ExponentialOperator(imgPGS4,r0)

# Exponential operator applied to the images, in order to stretch the intensity dynamics of light areas
r=1.7
imgExp_1= ExponentialOperator(imgGS1,r)
imgExp_2= ExponentialOperator(imgGS2,r)
imgExp_3= ExponentialOperator(imgGS3,r)
imgExp_P1= ExponentialOperator(imgMod_P1,r)
imgExp_P2= ExponentialOperator(imgMod_P2,r)
imgExp_P3= ExponentialOperator(imgMod_P3,r)
imgExp_P4= ExponentialOperator(imgMod_P4,r)

# Binarize the image into a foreground and background area
mask_1= BinMask(imgGS1)
mask_2= BinMask(imgGS2)
mask_3= BinMask(imgGS3)
mask_P1= BinMask(imgPGS1)
mask_P2= BinMask(imgPGS2)
mask_P3= BinMask(imgPGS3)
mask_P4= BinMask(imgPGS4)

# To avoid shadows in the edges of the apples being considered as defects, erode the mask with a 7x7 kernel
Kernel = np.ones((7,7),np.uint8)
maskEr_1 = cv2.erode(mask_1,Kernel,iterations = 3)
maskEr_2 = cv2.erode(mask_2,Kernel,iterations = 3)
maskEr_3 = cv2.erode(mask_3,Kernel,iterations = 3)
maskEr_P1 = cv2.erode(mask_P1,Kernel,iterations = 3)
maskEr_P2 = cv2.erode(mask_P2,Kernel,iterations = 3)
maskEr_P3 = cv2.erode(mask_P3,Kernel,iterations = 3)
maskEr_P4 = cv2.erode(mask_P4,Kernel,iterations = 3)

fig, axs = plt.subplots(1,3, constrained_layout=True)
axs[0].imshow(maskEr_1,cmap ='gray', vmin=0, vmax=255)
axs[0].set_title('Mask_1')
axs[1].imshow(maskEr_2,cmap ='gray', vmin=0, vmax=255)
axs[1].set_title('Mask_2')
axs[2].imshow(maskEr_3,cmap ='gray', vmin=0, vmax=255)
axs[2].set_title('Mask_3')
plt.show()

# Find all edges in the image with Canny's detector, using a very high threshold
lowThre=40
upThre=185
edges_1 = cv2.Canny(imgExp_1.astype(np.uint8),lowThre,upThre)
edges_2 = cv2.Canny(imgExp_2.astype(np.uint8),lowThre,upThre)
edges_3 = cv2.Canny(imgExp_3.astype(np.uint8),lowThre,upThre)
edges_P1 = cv2.Canny(imgExp_P1.astype(np.uint8),lowThre,upThre)
edges_P2 = cv2.Canny(imgExp_P2.astype(np.uint8),lowThre,upThre)
edges_P3 = cv2.Canny(imgExp_P3.astype(np.uint8),lowThre,upThre)
edges_P4 = cv2.Canny(imgExp_P4.astype(np.uint8),lowThre,upThre)

# Keep only the edges found within the binary mask
hole_1 = edges_1 & maskEr_1
hole_2 = edges_2 & maskEr_2
hole_3 = edges_3 & maskEr_3
hole_P1 = edges_P1 & maskEr_P1
hole_P2 = edges_P2 & maskEr_P2
hole_P3 = edges_P3 & maskEr_P3
hole_P4 = edges_P4 & maskEr_P4

# Apply a closing operator to the found edges, in order to have closed regions
MajAx=17
MinAx=15
Ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(MajAx,MinAx))
closing_1 = cv2.morphologyEx(hole_1, cv2.MORPH_CLOSE, Ker)
closing_2 = cv2.morphologyEx(hole_2, cv2.MORPH_CLOSE, Ker)
closing_3 = cv2.morphologyEx(hole_3, cv2.MORPH_CLOSE, Ker)
closing_P1 = cv2.morphologyEx(hole_P1, cv2.MORPH_CLOSE, Ker)
closing_P2 = cv2.morphologyEx(hole_P2, cv2.MORPH_CLOSE, Ker)
closing_P3 = cv2.morphologyEx(hole_P3, cv2.MORPH_CLOSE, Ker)
closing_P4 = cv2.morphologyEx(hole_P4, cv2.MORPH_CLOSE, Ker)

# Fill the holes inside the defect regions, by flood-filling, as done to obtain the binary mask
holeFilled_1 = BinMask(closing_1)
holeFilled_2 = BinMask(closing_2)
holeFilled_3 = BinMask(closing_3)
holeFilled_P1 = BinMask(closing_P1)
holeFilled_P2 = BinMask(closing_P2)
holeFilled_P3 = BinMask(closing_P3)
holeFilled_P4 = BinMask(closing_P4)

fig, axs = plt.subplots(1,3, constrained_layout=True)
axs[0].imshow(holeFilled_1,cmap ='gray', vmin=0, vmax=255)
axs[0].set_title('Defects_1')
axs[1].imshow(holeFilled_2,cmap ='gray', vmin=0, vmax=255)
axs[1].set_title('Defects_2')
axs[2].imshow(holeFilled_3,cmap ='gray', vmin=0, vmax=255)
axs[2].set_title('Defects_3')
plt.show()

plt.subplot(1,4,1)
plt.imshow(holeFilled_P1,cmap ='gray', vmin=0, vmax=255)
plt.subplot(1,4,2)
plt.imshow(holeFilled_P2,cmap ='gray', vmin=0, vmax=255)
plt.subplot(1,4,3)
plt.imshow(holeFilled_P3,cmap ='gray', vmin=0, vmax=255)
plt.subplot(1,4,4)
plt.imshow(holeFilled_P4,cmap ='gray', vmin=0, vmax=255)
plt.show()

# Apply image segmentation to detect the different defect regions, and enclose them in their MER
Blobs_1,N_Defect_1 = DefectSegmentation(holeFilled_1,imgGS1)
Blobs_2,N_Defect_2 = DefectSegmentation(holeFilled_2,imgGS2)
Blobs_3,N_Defect_3 = DefectSegmentation(holeFilled_3,imgGS3)
Blobs_P1,N_Defect_P1 = DefectSegmentation(holeFilled_P1,imgPGS1)
Blobs_P2,N_Defect_P2 = DefectSegmentation(holeFilled_P2,imgPGS2)
Blobs_P3,N_Defect_P3 = DefectSegmentation(holeFilled_P3,imgPGS3)
Blobs_P4,N_Defect_P4 = DefectSegmentation(holeFilled_P4,imgPGS4)

fig, axs = plt.subplots(1,3, constrained_layout=True)
axs[0].imshow(Blobs_1)
axs[0].set_title('Number of Defects:{}'.format(N_Defect_1))
axs[1].imshow(Blobs_2)
axs[1].set_title('Number of Defects:{}'.format(N_Defect_2))
axs[2].imshow(Blobs_3)
axs[2].set_title('Number of Defects:{}'.format(N_Defect_3))
plt.show()

fig, axs = plt.subplots(1,2, constrained_layout=True)
axs[0].imshow(Blobs_P1)
axs[0].set_title('Number of Defects:{}'.format(N_Defect_P1))
axs[1].imshow(Blobs_P2)
axs[1].set_title('Number of Defects:{}'.format(N_Defect_P2))
plt.show()

fig, axs = plt.subplots(1,2, constrained_layout=True)
axs[0].imshow(Blobs_P3)
axs[0].set_title('Number of Defects:{}'.format(N_Defect_P3))
axs[1].imshow(Blobs_P4)
axs[1].set_title('Number of Defects:{}'.format(N_Defect_P4))
plt.show()