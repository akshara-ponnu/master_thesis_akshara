#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#----------------------------------------segmentation data :image and mask processing-------------------------------------


# In[1]:


import os
import cv2
import pandas as pd
import numpy as np
import random
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
seed_value = 42

# 1. Set PYTHONHASHSEED environment variable
os.environ['PYTHONHASHSEED'] = str(seed_value)

np.random.seed(seed_value)

# 4. Set TensorFlow random seed
tf.random.set_seed(seed_value)

tf.config.experimental.enable_op_determinism()

print("NumPy random:", np.random.rand())
print("TensorFlow random:", tf.random.uniform([1]))




# In[ ]:


#data for defective images processing
#converting the polygon values from xml file 
#polygon values for cardboard used to mask the background and defect label values to give value white pixel to defective regions


# In[2]:


import os, cv2, numpy as np, xml.etree.ElementTree as ET
from glob import glob
xml_dir     = r"D:\dataset_seg\train"
images_out  = r'D:\dataset_seg\train\defective_input_images'  

os.makedirs(images_out, exist_ok=True)

print("images_out:", images_out, "exists", os.path.isdir(images_out))

#  define xml_files
xml_files = glob(os.path.join(xml_dir, '*.xml'))

count = 0
saved = 0

for xml_file in xml_files:
    count += 1
    root = ET.parse(xml_file).getroot()
    print(root)
    file_name = root.find('filename')
    if file_name is not None and file_name.text:
        image_path = os.path.join(xml_dir, os.path.basename(file_name.text))
        image = cv2.imread(image_path)
        print(image.shape[:2])
        


# In[7]:


#defective image creation
import os, cv2, numpy as np, xml.etree.ElementTree as ET
from glob import glob
xml_dir     = r"D:\dataset_seg\train"
images_out  = r'D:\dataset_seg\defective_input_images'  
os.makedirs(images_out, exist_ok=True)
print("images_out:", images_out, "exists", os.path.isdir(images_out))

#  define xml_files
xml_files = glob(os.path.join(xml_dir, '*.xml'))
skipped = []
count = 0
saved = 0
no_polygon=[]

for xml_file in xml_files:# loop through the xml files
    count += 1
    root = ET.parse(xml_file).getroot() 
    base_xml = os.path.basename(xml_file)
    # get filename and path
    file_name = root.find('filename')
    path_name = root.find('path')
    
     # Missing filename/path
    if path_name is not None and path_name.text:
        image_path = os.path.join(xml_dir, os.path.basename(path_name.text))
    elif file_name is not None and file_name.text:
        image_path = os.path.join(xml_dir, file_name.text)
    else:
        print(f"❌ No filename {xml_file}")
        skipped.append((base_xml, "missing filename"))
        continue
     # Image not found
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Image not found: {image_path}")
        skipped.append((base_xml, "missing filename"))
        continue

    h, w = image.shape[:2] # getting height and width from image 

    # build mask  
    mask = np.zeros((h, w), dtype=np.uint8) # initially mask blank
    cardboard_objs =[]
    #checking for cardboard objects
    for obj in root.findall('.//object'):
        if (obj.find('name') is not None and (obj.find('name').text or '').strip().lower() == 'cardboard'):
             cardboard_objs.append(obj) #appending cardboard objects
    if not cardboard_objs:
        print(f"❌No cardboard object in {os.path.basename(xml_file)}")
        skipped.append((base_xml, "missing cardboard"))
        continue
    #  checking cardboard objects available or not 
    total_polys = 0
     # find polygon annotations inside cardboard objects
    for obj in cardboard_objs:
        polys = obj.findall('.//polygon') # getting the polygon
        for poly in polys:
            pts = []
            i = 1
             #read polygon points
            while True:
                x = poly.find(f'x{i}')# x coordinate 
                y = poly.find(f'y{i}')# y coordinate 
                if x is None or y is None:
                    break
                 # x coordinate between 0 and w-1(within image size)
                xi = np.clip(int(round(float(x.text))), 0, w - 1)
                 # y coordinate between 0 and h-1(within image size)
                yi = np.clip(int(round(float(y.text))), 0, h - 1)
                 # add coordinates to polygon points
                pts.append([xi, yi])
                i += 1
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)#fill the points with white pixels
                total_polys += 1

    if total_polys == 0:
        filename=os.path.basename(xml_file)
        print(f"❌ No polygon for cardboard in {os.path.basename(xml_file)}")
        no_polygon.append(filename)
        skipped.append((base_xml, "no polygon"))
        continue
    
    # keep  cardboard,  background to black
    color_on_black=np.zeros_like(image)
    color_on_black[mask> 0]=image[mask > 0]#copying pixels from image 
    
    
     #output filenames
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_img  = os.path.join(images_out, f"{base}.jpg")
    final_img  = cv2.imwrite(out_img, color_on_black, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"saving {base}: final_image={final_img}, out_path={out_img}")
    if final_img:
        saved += 1

print(f" XMLs seen: {count}, RGB on black saved: {saved}")
print("no polygon",no_polygon)
print(f"Skipped total:  {len(skipped)}")
print("Skipped files:", skipped)

# list a few saved files
try:
    print("Sample saved images:", sorted(os.listdir(images_out))[:5])
except Exception as e:
    print("List error:", e)


# In[ ]:


#mask creation on defective


# In[8]:


import os, cv2, numpy as np, xml.etree.ElementTree as ET
from glob import glob

xml_dir     = r"D:\dataset_seg\train"
images_out  = r'D:\dataset_seg\defective_input_masks'  # mask folder
os.makedirs(images_out, exist_ok=True)
print("images_out:", images_out, "exists", os.path.isdir(images_out))

xml_files = glob(os.path.join(xml_dir, '*.xml'))

count = 0
saved = 0
# loop through the xml files
for xml_file in xml_files:
    count += 1
    root = ET.parse(xml_file).getroot()

    # get image filename and  path
    file_name = root.find('filename')
    path_name = root.find('path')
    
    # Missing filename/path or not 
    if path_name is not None and path_name.text:
        image_path = os.path.join(xml_dir, os.path.basename(path_name.text))
    elif file_name is not None and file_name.text:
        image_path = os.path.join(xml_dir, file_name.text)
    else:
        print(f" No filename {xml_file}")
        continue
    # checking image available or not
    image = cv2.imread(image_path)
    if image is None:
        print(f" Image not found: {image_path}")
        continue

    h, w = image.shape[:2] # getting height and width
    mask = np.zeros((h, w), dtype=np.uint8)  # initially mask blank

    cardboard_objs = []
    defect_objs = []
    #checking for cardboard and defective objects
    for obj in root.findall('.//object'):
        name = (obj.find('name').text or '').strip().lower() if obj.find('name') is not None else ""
        if name == 'cardboard':
            cardboard_objs.append(obj)
        elif name == 'defect':
            defect_objs.append(obj)

    if not cardboard_objs:
        print(f" No cardboard object in {os.path.basename(xml_file)}")
        continue
    if not defect_objs:
        print(f" No defect object in {os.path.basename(xml_file)}")
        continue

    total_polys = 0

    # Fill cardboard with black
    cardboard_mask = np.zeros((h, w), dtype=np.uint8)
    for obj in cardboard_objs:
        for poly in obj.findall('.//polygon'):
            pts = []
            i = 1
            #read polygon points
            while True:
                x = poly.find(f'x{i}')#x coordinate 
                y = poly.find(f'y{i}')# y coordinate
                if x is None or y is None:
                    break
                xi = np.clip(int(round(float(x.text))), 0, w - 1)
                yi = np.clip(int(round(float(y.text))), 0, h - 1)
                pts.append([xi, yi])
                i += 1
            if len(pts) >= 3:
                cv2.fillPoly(cardboard_mask, [np.array(pts, np.int32)], 1)
                total_polys += 1

    #   use inside cardboard region
    mask[cardboard_mask == 1] = 0

    # Fill defects as white (255),inside cardboard
    for obj in defect_objs:
        for poly in obj.findall('.//polygon'):
            pts = []
            i = 1
            while True:
                x = poly.find(f'x{i}')
                y = poly.find(f'y{i}')
                if x is None or y is None:
                    break
                xi = np.clip(int(round(float(x.text))), 0, w - 1) # x coordinate 
                yi = np.clip(int(round(float(y.text))), 0, h - 1) # y coordinate 
                pts.append([xi, yi])
                i += 1
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)  #defect as white
                total_polys += 1

    if total_polys == 0:
        file_name=os.path.basename(xml_file)
        print(f" No polygons in {os.path.basename(xml_file)}")
        continue

    base = os.path.splitext(os.path.basename(xml_file))[0]
    out_path = os.path.join(images_out, base + ".png")

    cv2.imwrite(out_path, mask)
    saved += 1
    print(f" saved mask {out_path}")

print(f" XMLs seen: {count}, masks saved: {saved}")

# list a few saved files
try:
    print("Sample saved masks:", sorted(os.listdir(images_out))[:5])
except Exception as e:
    print("List error:", e)


# In[5]:


#defective

img_folder =  r'D:\dataset_seg\defective_input_images'
mask_folder =  r"D:\dataset_seg\defective_mask_images" 
all_files = os.listdir(img_folder)
print(" Total files in 'defective':", len(all_files))

validation_images = []
skipped_files = []

for file in all_files:
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        mask_name = os.path.splitext(file)[0] + '.png'
       
        mask_path = os.path.join(mask_folder, mask_name)
        print(mask_path)
        if os.path.exists(mask_path):
             validation_images .append(file)
        else:
            skipped_files.append(file)
    else:
        skipped_files.append(file)

print("validation images",len(validation_images))
print("Skipped files:", len(skipped_files))


# In[ ]:


# some images to add the defective class


# In[9]:


import os, cv2, numpy as np, xml.etree.ElementTree as ET
from glob import glob

xml_dir     = r"C:\Users\AKSHARA\Downloads\restnew\train"
images_out  = r'C:\Users\AKSHARA\Downloads\restnew\defective_input_images'  

os.makedirs(images_out, exist_ok=True)

print("images_out:", images_out, "exists", os.path.isdir(images_out))

#  define xml_files
xml_files = glob(os.path.join(xml_dir, '*.xml'))

count = 0
saved = 0

for xml_file in xml_files:
    count += 1
    root = ET.parse(xml_file).getroot()

   
    file_name = root.find('filename')
    path_name = root.find('path')
    if path_name is not None and path_name.text:
        image_path = os.path.join(xml_dir, os.path.basename(path_name.text))
    elif file_name is not None and file_name.text:
        image_path = os.path.join(xml_dir, file_name.text)
    else:
        print(f" No filename {xml_file}")
        continue

    image = cv2.imread(image_path)
    if image is None:
        print(f" Image not found: {image_path}")
        continue

    h, w = image.shape[:2]

    # build mask  
    mask = np.zeros((h, w), dtype=np.uint8)
    cardboard_objs =[]
    for obj in root.findall('.//object'):
        if (obj.find('name') is not None and (obj.find('name').text or '').strip().lower() == 'cardboard'):
             cardboard_objs.append(obj)
          
    
    if not cardboard_objs:
        print(f" No cardboard object in {os.path.basename(xml_file)}")
        continue

    total_polys = 0
    for obj in cardboard_objs:
        polys = obj.findall('.//polygon')
        for poly in polys:
            pts = []
            i = 1
            while True:
                x = poly.find(f'x{i}')
                y = poly.find(f'y{i}')
                if x is None or y is None:
                    break
                xi = np.clip(int(round(float(x.text))), 0, w - 1)
                yi = np.clip(int(round(float(y.text))), 0, h - 1)
                pts.append([xi, yi])
                i += 1
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
                total_polys += 1

    if total_polys == 0:
        print(f" No polygon for cardboard in {os.path.basename(xml_file)}")
        continue

    # keep  cardboard,  background to black
    
    color_on_black=np.zeros_like(image)
    color_on_black[mask> 0]=image[mask > 0]#copying pixels from image 
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_img  = os.path.join(images_out, f"{base}.jpg")

    final_img  = cv2.imwrite(out_img, color_on_black, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f" saving {base}: final_image={final_img}, out_path={out_img}")
    if final_img:
        saved += 1

print(f" XMLs seen: {count}, RGB-on-black saved: {saved}")

# list a few saved files
try:
    print("Sample saved images:", sorted(os.listdir(images_out))[:5])
except Exception as e:
    print("List error:", e)


# In[12]:


import os, cv2, numpy as np, xml.etree.ElementTree as ET
from glob import glob

xml_dir     = r'C:\Users\AKSHARA\Downloads\restnew\train'
images_out  = r"C:\Users\AKSHARA\Downloads\restnew\defective_mask_images" 

os.makedirs(images_out, exist_ok=True)
print("images_out:", images_out, "exists", os.path.isdir(images_out))

xml_files = glob(os.path.join(xml_dir, '*.xml'))

count = 0
saved = 0

for xml_file in xml_files:
   count += 1
   root = ET.parse(xml_file).getroot()

   # get image file path
   file_name = root.find('filename')
   path_name = root.find('path')
   if path_name is not None and path_name.text:
       image_path = os.path.join(xml_dir, os.path.basename(path_name.text))
   elif file_name is not None and file_name.text:
       image_path = os.path.join(xml_dir, file_name.text)
   else:
       print(f" No filename {xml_file}")
       continue

   image = cv2.imread(image_path)
   if image is None:
       print(f" Image not found: {image_path}")
       continue

   h, w = image.shape[:2]
   mask = np.zeros((h, w), dtype=np.uint8)    

   cardboard_objs = []
   defect_objs = []

   for obj in root.findall('.//object'):
       name = (obj.find('name').text or '').strip().lower() if obj.find('name') is not None else ""
       if name == 'cardboard':
           cardboard_objs.append(obj)
       elif name == 'defect':
           defect_objs.append(obj)

   if not cardboard_objs:
       print(f" No cardboard object in {os.path.basename(xml_file)}")
       continue
   if not defect_objs:
       print(f" No defect object in {os.path.basename(xml_file)}")
       continue

   total_polys = 0

   # Fill cardboard with black
   cardboard_mask = np.zeros((h, w), dtype=np.uint8)
   for obj in cardboard_objs:
       for poly in obj.findall('.//polygon'):
           pts = []
           i = 1
           while True:
               x = poly.find(f'x{i}')
               y = poly.find(f'y{i}')
               if x is None or y is None:
                   break
               xi = np.clip(int(round(float(x.text))), 0, w - 1)
               yi = np.clip(int(round(float(y.text))), 0, h - 1)
               pts.append([xi, yi])
               i += 1
           if len(pts) >= 3:
               cv2.fillPoly(cardboard_mask, [np.array(pts, np.int32)], 1)
               total_polys += 1

   # use inside cardboard region
   mask[cardboard_mask == 1] = 0

   # Fill defects as white (255) , inside cardboard
   for obj in defect_objs:
       for poly in obj.findall('.//polygon'):
           pts = []
           i = 1
           while True:
               x = poly.find(f'x{i}')
               y = poly.find(f'y{i}')
               if x is None or y is None:
                   break
               xi = np.clip(int(round(float(x.text))), 0, w - 1)
               yi = np.clip(int(round(float(y.text))), 0, h - 1)
               pts.append([xi, yi])
               i += 1
           if len(pts) >= 3:
               cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
               total_polys += 1

   if total_polys == 0:
       file_name=os.path.basename(xml_file)
       print(f" No polygons in {os.path.basename(xml_file)}")
       continue

   base = os.path.splitext(os.path.basename(xml_file))[0]
   out_path = os.path.join(images_out, base + ".png")

   cv2.imwrite(out_path, mask)
   saved += 1
   print(f" saved mask {out_path}")

print(f" XMLs seen: {count}, masks saved: {saved}")

# list a few saved files
try:
   print("Sample saved masks:", sorted(os.listdir(images_out))[:5])
except Exception as e:
   print("List error:", e)


# In[ ]:


#------------------------------nondefective images----------------------------------------------------------------------
# non-defective images contain cardboard images with background masked and the mask is blank mask which is zero pixels showing 
# non defective areas


# In[11]:


#nondefective

import os, cv2, numpy as np, xml.etree.ElementTree as ET
from glob import glob

xml_dir     = r"D:\dataset_seg\nondefect\train"   # XMLs + originals
images_out  = r'D:\dataset_seg\nondefect\non_defective_input'         # color inputs 
masks_out   = r'D:\dataset_seg\nondefect\nondefective_masks'   # binary masks

os.makedirs(images_out, exist_ok=True)
os.makedirs(masks_out,  exist_ok=True)

print("images_out:", images_out, "exists", os.path.isdir(images_out))# image folder
print("masks_out :", masks_out,  "exists", os.path.isdir(masks_out))# mask folder

no_polygon=[]

# define xml_files
xml_files = glob(os.path.join(xml_dir, '*.xml'))

processed = 0
saved = 0
# loop through xml files
for xml_file in xml_files:
    processed += 1
    root = ET.parse(xml_file).getroot()
#
    file_name = root.find('filename')
    path_name = root.find('path')
    if path_name is not None and path_name.text:
        image_path = os.path.join(xml_dir, os.path.basename(path_name.text))
    elif file_name is not None and file_name.text:
        image_path = os.path.join(xml_dir, file_name.text)
    else:
        print(f" No filename {xml_file}")
        continue

    image = cv2.imread(image_path)
    if image is None:
        print(f" Image not found: {image_path}")
        continue 
    h, w = image.shape[:2]
    # build mask
    mask = np.zeros((h, w), dtype=np.uint8)
    polys = root.findall('.//polygon')
    if not polys:
        file_name=os.path.basename(xml_file)
        print(f" No polygon in {os.path.basename(xml_file)}")
        no_polygon.append(file_name)
        continue

    for poly in polys:
        pts = []
        i = 1
        while True:
            x = poly.find(f'x{i}')
            y = poly.find(f'y{i}')
            if x is None or y is None:
                break
            xi = np.clip(int(float(x.text)), 0, w - 1)
            yi = np.clip(int(float(y.text)), 0, h - 1)
            pts.append([xi, yi])
            i += 1
        if len(pts) >= 3:
            cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)

     # keep cardboard , black background
    color_on_black = cv2.bitwise_and(image, image, mask=mask)
    # output files 
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_img  = os.path.join(images_out, f"{base}.jpg")
    out_mask = os.path.join(masks_out,  f"{base}.png")
    # save image and mask
    final_img  = cv2.imwrite(out_img,  color_on_black, [cv2.IMWRITE_JPEG_QUALITY, 95])
    final_mask = cv2.imwrite(out_mask,np.zeros_like(mask)) # blank mask

    print(f" saving {base}: final_image={final_img}, final_ok={final_mask}, mask_path={out_mask}")
    if final_mask:
        saved += 1

print(f" XMLs seen: {processed}, masks saved: {saved}")
print("no polygon filename",no_polygon)
# list a few saved files
try:
    print("Sample saved masks:", sorted(os.listdir(masks_out))[:5])
except Exception as e:
    print("List error:", e)


# In[13]:


#copying 573 images
import pandas as pd
import os, shutil, random

data_path= r"D:\dataset_seg\nondefect"
print(os.listdir(data_path))

img_new=r'D:\dataset_seg\non_defective_images'
mask_new=r'D:\dataset_seg\non_defective_masks'
os.makedirs(img_new, exist_ok=True)
os.makedirs(mask_new, exist_ok=True)

images_dir = os.path.join(data_path, "non_defective_input")
masks_dir  = os.path.join(data_path, "nondefective_masks")

filepaths, mask_paths = [], []
filepath_new, mask_paths_new = [], []

# collect all matched pairs 
for img in os.listdir(images_dir):
    if img.lower().endswith((".jpg", ".jpeg", ".png")):
        base = os.path.splitext(img)[0]
        mask_name = base + ".png"
        mask_file_path = os.path.join(masks_dir, mask_name)

        if os.path.exists(mask_file_path):
            img_file_path = os.path.join(images_dir, img)
            filepaths.append(img_file_path)
            mask_paths.append(mask_file_path)
            filepath_new.append(os.path.join(img_new, img))
            mask_paths_new.append(os.path.join(mask_new, mask_name))

# keep a random 573
N = 573
total = len(filepaths)
if total > N:
    random.seed(42)
    idx = random.sample(range(total), N)
    filepaths      = [filepaths[i] for i in idx]
    mask_paths     = [mask_paths[i] for i in idx]
    filepath_new   = [filepath_new[i] for i in idx]
    mask_paths_new = [mask_paths_new[i] for i in idx]

print("Matched pairs to copy:", len(filepaths))

# copy files
for src, dst in zip(filepaths, filepath_new):
    shutil.copy2(src, dst)
for src, dst in zip(mask_paths, mask_paths_new):
    shutil.copy2(src, dst)

print("Copied images to:", img_new)
print("Copied masks to :", mask_new)

