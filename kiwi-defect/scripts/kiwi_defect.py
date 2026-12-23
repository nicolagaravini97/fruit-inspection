import cv2
import numpy as np
from matplotlib import pyplot as plt

BACKGROUND=0
FOREGROUND=255

# Function creating a binarized mask of the input image
def BinMask(x):
    Th,Im_th = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    Im_floodfill = Im_th.copy()
    NROWS, NCOLS = Im_th.shape[:2]
    Mask = np.zeros((NROWS+2, NCOLS+2), np.uint8)
    cv2.floodFill(Im_floodfill, Mask, (0,0), 255)
    Im_floodfill_inv = cv2.bitwise_not(Im_floodfill)
    # Combine the thresholded image with the inverted flood filled image using bitwise OR operation 
    # to obtain the final foreground mask with holes filled in.
    Im_out = Im_th | Im_floodfill_inv

    return Im_out

def ExponentialOperator(x,r):
    Exp_img = ((x/255)**r) *255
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
   
# Given a segmented image, the function returns only the blob with higher area
def FindMaxBlob(x,CC):
    N_blob=CC.shape[0]
    Area=np.empty(N_blob)

    # Compute the area of each blob, by increasing the corresponding cell of the matrix once a pixel belonging
    # to that region is found
    for k in range(N_blob):
        Imask=x.copy()
        Imask[x==CC[k]]=255
        Imask[x!=CC[k]]=0
        Area[k]=cv2.countNonZero(Imask)

    k=np.argmax(Area)
    Imask=x.copy()
    Imask[x==CC[k]]=255
    Imask[x!=CC[k]]=0
    return Imask

# Implementation of the modified two-scans algorithm, to segment the binarized image
def BlobSegmentation(x):
    NROWS, NCOLS = x.shape[:2]
    N_Label=0
    C=np.empty(250,dtype=np.int8)
    C[0]=BACKGROUND
    I=x.copy()

    for i in range(NROWS-1):            # First scan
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

    for i in range(NROWS-1):            # Second scan
        for j in range(NCOLS-1):
            if I[i,j] >BACKGROUND:
                I[i,j]=C[I[i,j]]
    CC=np.unique(C[1:N_Label+1])
    N_Blob=CC.shape[0]
    
    grayLevel=100/N_Blob                # Assign different grayscale intensities to the blobs
    for k in range(N_Blob):
        I[I==CC[k]]=(k+1)*grayLevel
        CC[k]=(k+1)*grayLevel

    return I,CC

# Implementation of the modified two-scans algorithm, to segment the image containing the defect regions
def DefectSegmentation(x,y):
    NROWS,NCOLS = x.shape[:2]
    N_Label=0
    C=np.empty(200,dtype=np.int8)
    C[0]=BACKGROUND
    I=x.copy()

    for i in range(NROWS-1):            # First scan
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

    for i in range(NROWS-1):            # Second scan
        for j in range(NCOLS-1):
            if I[i,j] >0:
                I[i,j]=C[I[i,j]]

    CC=np.unique(C[1:N_Label+1])
    N_Blob=CC.shape[0]
    yCol = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
    for k in range(N_Blob):             # Draw the minimum enclosing rectangle for each blob
        Imask=I.copy()
        Imask[I==CC[k]]=255
        Imask[I!=CC[k]]=0
        box=FindMER(Imask)
        cv2.drawContours(yCol, [box], 0, (0,0,255), 2)

    return yCol,N_Blob

### MAIN ###

imgGS6 = cv2.imread('C0_000006.png', cv2.IMREAD_GRAYSCALE)
imgGS7 = cv2.imread('C0_000007.png', cv2.IMREAD_GRAYSCALE)
imgGS8 = cv2.imread('C0_000008.png', cv2.IMREAD_GRAYSCALE)
imgGS9 = cv2.imread('C0_000009.png', cv2.IMREAD_GRAYSCALE)
imgGS10 = cv2.imread('C0_000010.png',cv2.IMREAD_GRAYSCALE)

r=0.3
imgExp_6 = ExponentialOperator(imgGS6,r)
imgExp_7 = ExponentialOperator(imgGS7,r)
imgExp_8 = ExponentialOperator(imgGS8,r)
imgExp_9 = ExponentialOperator(imgGS9,r)
imgExp_10 = ExponentialOperator(imgGS10,r)

# Binarize the image into a foreground and background area
mask_6 = BinMask(imgGS6)
mask_7 = BinMask(imgGS7)
mask_8 = BinMask(imgGS8)
mask_9 = BinMask(imgGS9)
mask_10 = BinMask(imgGS10)

# To avoid shadows in the edges of the apples being considered as defects, erode the mask with a 3x3 kernel
Kernel = np.ones((3,3),np.uint8)
maskEr_6 = cv2.erode(mask_6,Kernel,iterations = 3)
maskEr_7 = cv2.erode(mask_7,Kernel,iterations = 3)
maskEr_8 = cv2.erode(mask_8,Kernel,iterations = 3)
maskEr_9 = cv2.erode(mask_9,Kernel,iterations = 3)
maskEr_10 = cv2.erode(mask_10,Kernel,iterations = 3)

# Segment each binarized image, and keep only the higher area blob, corresponding to the kiwi
blob_6,BlobColor_6 = BlobSegmentation(maskEr_6)
kiwi_6=FindMaxBlob(blob_6,BlobColor_6)

blob_7,BlobColor_7 = BlobSegmentation(maskEr_7)
kiwi_7=FindMaxBlob(blob_7,BlobColor_7)

blob_8,BlobColor_8 = BlobSegmentation(maskEr_8)
kiwi_8=FindMaxBlob(blob_8,BlobColor_8)

blob_9,BlobColor_9 = BlobSegmentation(maskEr_9)
kiwi_9=FindMaxBlob(blob_9,BlobColor_9)

blob_10,BlobColor_10 = BlobSegmentation(maskEr_10)
kiwi_10=FindMaxBlob(blob_10,BlobColor_10)

# Find all edges in the image with Canny's detector, using a very high threshold
lowThre = 50
upThre = 190
edges_6 = cv2.Canny(imgExp_6.astype(np.uint8),lowThre,upThre)
edges_7 = cv2.Canny(imgExp_7.astype(np.uint8),lowThre,upThre)
edges_8 = cv2.Canny(imgExp_8.astype(np.uint8),lowThre,upThre)
edges_9 = cv2.Canny(imgExp_9.astype(np.uint8),lowThre,upThre)
edges_10 = cv2.Canny(imgExp_10.astype(np.uint8),lowThre,upThre)

# Keep only the edges found within the binary mask
hole_6 = edges_6 & kiwi_6
hole_7 = edges_7 & kiwi_7
hole_8 = edges_8 & kiwi_8
hole_9 = edges_9 & kiwi_9
hole_10 = edges_10 & kiwi_10

# Open by a 1x2 kernel, to remove from the found edges the one due to the stern of the kiwi
kerO = cv2.getStructuringElement(cv2.MORPH_RECT,(1,2))
opening_6 = cv2.morphologyEx(hole_6, cv2.MORPH_OPEN, kerO)
opening_7 = cv2.morphologyEx(hole_7, cv2.MORPH_OPEN, kerO)
opening_8 = cv2.morphologyEx(hole_8, cv2.MORPH_OPEN, kerO)
opening_9 = cv2.morphologyEx(hole_9, cv2.MORPH_OPEN, kerO)
opening_10 = cv2.morphologyEx(hole_10, cv2.MORPH_OPEN, kerO)

# Apply a closing operator to the found edges, in order to have closed regions
kerC=cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
closing_6 = cv2.morphologyEx(opening_6, cv2.MORPH_CLOSE, kerC)
closing_7 = cv2.morphologyEx(opening_7, cv2.MORPH_CLOSE, kerC)
closing_8 = cv2.morphologyEx(opening_8, cv2.MORPH_CLOSE, kerC)
closing_9 = cv2.morphologyEx(opening_9, cv2.MORPH_CLOSE, kerC)
closing_10 = cv2.morphologyEx(opening_10, cv2.MORPH_CLOSE, kerC)

# Fill the holes inside the defect regions, by flood-filling, as done to obtain the binary mask
holeFilled_6 = BinMask(closing_6)
holeFilled_7 = BinMask(closing_7)
holeFilled_8 = BinMask(closing_8)
holeFilled_9 = BinMask(closing_9)
holeFilled_10 = BinMask(closing_10)

# Apply image segmentation to detect the different defect regions, and enclose them in their MER
Defect_6,N_Defect_6 = DefectSegmentation(holeFilled_6,imgGS6)
Defect_7,N_Defect_7 = DefectSegmentation(holeFilled_7,imgGS7)
Defect_8,N_Defect_8 = DefectSegmentation(holeFilled_8,imgGS8)
Defect_9,N_Defect_9 = DefectSegmentation(holeFilled_9,imgGS9)
Defect_10,N_Defect_10 = DefectSegmentation(holeFilled_10,imgGS10)

fig, axs = plt.subplots(1,5, constrained_layout=True)
axs[0].imshow(Defect_6)
axs[0].set_title('Number of Defects:{}'.format(N_Defect_6))
axs[1].imshow(Defect_7)
axs[1].set_title('Number of Defects:{}'.format(N_Defect_7))
axs[2].imshow(Defect_8)
axs[2].set_title('Number of Defects:{}'.format(N_Defect_8))
axs[3].imshow(Defect_9)
axs[3].set_title('Number of Defects:{}'.format(N_Defect_9))
axs[4].imshow(Defect_10)
axs[4].set_title('Number of Defects:{}'.format(N_Defect_10))
plt.show()

