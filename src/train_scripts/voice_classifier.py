
'''
project: SUR Projekt
file: vocice_classfier.py
author: Lucia Šírová <xsirov01>

Python script for training and classifying voice files.
'''
import os
from glob import glob
import argparse

import numpy as np
from numpy.random import randint

from scipy.io import wavfile

from utils import train_gmm, logpdf_gmm, mfcc

parser = argparse.ArgumentParser(description="Speaker recognition using GMMs")
parser.add_argument('--train_dir', type=str, default='train/', help='Path to training data directory')
parser.add_argument('--test_dir', type=str, default='dev/', help='Path to testing data directory')

args = parser.parse_args()
train_dir = args.train_dir
test_dir = args.test_dir

train_data = {}
test_data = {}
train_data_index = {}

# Extracts MFCC features from all .wav files in a given directory
# This function is based on original function from ikrlib and modified to filter frames with low energy and apply CMN
def wav16khz2mfcc(path):
    features = {}
    for f in glob(path + '/*.wav'):
        rate, s = wavfile.read(f)
        assert rate == 16000
        
        mfcc_feats = mfcc(s, 400, 240, 512, 16000, 23, 13)
        # Silence removal
        # Extract the energy from 0th mfcc coefficient
        energy = mfcc_feats[:, 0]
        # Compute the 50th percentile of energy
        energy_threshold = np.percentile(energy, 50)
        # Keep only frames with energy above this threshold
        mfcc_feats = mfcc_feats[energy > energy_threshold]
        # Do cepstral mean normalization - reduces distortions caused by echo, different distances from microphone
        mfcc_feats -= np.mean(mfcc_feats, axis=0)

        features[f] = mfcc_feats

    return features

# Extract person_id from filename
def get_person_id(path):
    for file_name in os.listdir(path):
        if file_name.endswith('.wav'):
            return file_name.split('_')[0]
        
# Extract file name of recording from whole path
def get_recording_file_name(path):
    basename = os.path.basename(path)  
    filename_no_ext = os.path.splitext(basename)[0] 
    return filename_no_ext
    
# Loading training data
# Go thorugh each persons directory
for i in range(1, 32):
    path_train = os.path.join(train_dir, str(i))  # Path to persons folder

    person_id = get_person_id(path_train)
    mfccs_train_recordings = wav16khz2mfcc(path_train)

    # All matrices from mfccs of individual recordings stores in list
    train_data[person_id] = list(mfccs_train_recordings.values())
    # We are also mapping folder index (class) to person, so that we can see what class is predicted for each recording
    train_data_index[person_id] = i

print("Done loading training data")

# Loading testing data
# Go thorugh each persons directory
for i in range(1, 32):
    path_test = os.path.join(test_dir, str(i))  # Path to persons folder

    mfcc_test_recordings = wav16khz2mfcc(path_test)
    test_data[i] = list(mfcc_test_recordings.items())

print("Done loading testing data")

# Stack all matrices of inidividual recordings into one matrix for each person
for person_id in train_data:
    train_data[person_id] = np.vstack(train_data[person_id])

# GMM 
# Number of gaussian mixture components
gmm_number = 32
MUs = {}
COVs = {}
Ws = {}

# Compute for each person
for person_id in train_data:
    # Use mean vectors to randomly selected data points from one person
    MUs[person_id] = (train_data[person_id])[randint(1, len(train_data[person_id]), gmm_number)]
    # Initialize variance vectors
    COVs[person_id] = [np.var(train_data[person_id], axis=0)] * gmm_number
    # Use uniform distribution as initial guess for the weights
    Ws[person_id] = np.ones(gmm_number) / gmm_number

# Train gmm for each person
for person_id in train_data:
    data = train_data[person_id]
    for jj in range(50):
        Ws[person_id], MUs[person_id], COVs[person_id], ttl = train_gmm(data, Ws[person_id], MUs[person_id], COVs[person_id])

print("Done training GMM")

results = []
# Now run recognition for every person
for person_index in test_data:
    # Get list of recordings for one person
    recordings_of_person = test_data[person_index]
    
    # Go over each test recording for the given person
    for file_name, mfcc_test in recordings_of_person:
        scores = {} # Dict for storing log likelihoods for each person 

        # Evaluate the test recording against all trained GMMs
        for person_id in train_data:
            ll = logpdf_gmm(mfcc_test, Ws[person_id], MUs[person_id], COVs[person_id])
            total_ll = np.sum(ll) # sum frame likelihoods 
            scores[person_id] = total_ll 

        # Find id of person who is most likely to be speaking in given recording
        best_id = max(scores, key=scores.get)
        # Map best matching person_id to directory index/class 
        predicted_class = train_data_index[best_id] 
        # Order scores according to index so we can display them in result
        ordered_scores = [scores[person_id] for person_id in train_data_index.keys()]
        
        file_name_output = get_recording_file_name(file_name)
        row = [file_name_output, predicted_class] + ordered_scores
        results.append(row)

# Writing results into file
with open('voice_results.txt', 'w', encoding="ascii") as f:
    for record in results:
        segment_name = record[0]
        predicted_class = record[1]
        scores = record[2:]

        line = "{} {} ".format(segment_name, predicted_class)
        line += " ".join(["{:.2f}".format(score) for score in scores])
        f.write(line + "\n")

print("Done writing voice classification results to voice_results.txt")

# Calculate accuracy
correct = 0
total = 0
for record in results:
    file_name = record[0] 
    predicted_class = int(record[1])
    true_person_id = file_name.split('_')[0]
    true_class = train_data_index[true_person_id]
    if true_class == predicted_class:
        correct += 1
    total += 1

accuracy = correct / total * 100.0
print("Voice classifier recognition accuracy: {:.2f}% ({} out of {})".format(accuracy, correct, total))

