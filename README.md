# Leaf Classification Project 

## Aim 
This dissertation aims to investigate the effectiveness of classical computer vision techniques for plant identification using leaf images 

## how to run

Extract the 2012 imageclef dataset from: https://www.imageclef.org/2012/plant 

put the train and test data into folders under data folder 

make sure they have the xml

replace the test xmls with the test with ground truth xmls for feature extraction 


## Sequencing 

Run build_dataset.py
Run final_analysis.py
Run cnn_baseline.py

moving the test and train csvs into their directories under outputs should run the code without needing to extract images and build dataset again. 



