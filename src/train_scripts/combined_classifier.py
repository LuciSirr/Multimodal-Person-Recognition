
'''
project: SUR Projekt
file: combined_classifier.py
author: Daniel Blaško <xblask05>, Lucia Šírová <xsirov01>

Python script for classification with combined classifier.
'''

import subprocess
import numpy as np
import os
import argparse

parser = argparse.ArgumentParser(description="Combine voice and image classifier results.")
parser.add_argument('--train_dir_image', required=True, help='Path to image training directory')
parser.add_argument('--train_dir_voice', required=True, help='Path to voice training directory')
parser.add_argument('--test_dir', required=True, help='Path to test directory')
parser.add_argument('--train_img_model', action="store_true", help='Switch deciding whether to train new model from scratch or use an existing model for testing')

args = parser.parse_args()
train_dir_image = args.train_dir_image
train_dir_voice = args.train_dir_voice
test_dir = args.test_dir
train_img_model = args.train_img_model

path_voice_results = "voice_results.txt"
path_image_results = "image_results.txt"
path_test_data = test_dir


# Loads scores from results.txt file 
def load_scores(file_path):
    voice_scores = {}

    with open(file_path, 'r') as f:
        for line in f:
            # Parsing of one line 
            parts = line.strip().split()
            file_id = parts[0]
            predicted_class = int(parts[1])
            scores = list(map(float, parts[2:]))

            # Storing individual record under file name 
            voice_scores[file_id] = {
                'predicted_class': predicted_class,
                'scores': scores
            }

    return voice_scores


# Fuses loglikelihoods of voice and image classifier together as weighted sum
# alpha is weight of voice classifier
def fuse_scores(voice_scores, image_scores, alpha=0.65):
    fused_results = []
    
    for file_id in voice_scores:
  
        voice_data = voice_scores[file_id]
        image_data = image_scores[file_id]

        # Weighted sum fusion
        fused = [alpha * v + (1 - alpha) * i for v, i in zip(voice_data['scores'], image_data['scores'])]

        # Predict class with highest score
        predicted_class = np.argmax(fused) + 1 

        fused_results.append((file_id, predicted_class, fused))

    return fused_results


# Running individual classifiers
subprocess.run(["python3", "voice_classifier.py", "--test_dir", test_dir, "--train_dir", train_dir_voice], check=True)
if (train_img_model):
    subprocess.run(["python3", "image_model_train.py", "--train_dir", train_dir_image], check=True)

subprocess.run(["python3", "image_validation.py", "--val_dir", test_dir], check=True)

voice_scores = load_scores(path_voice_results)
image_scores = load_scores(path_image_results)

# Computing fused scores of voice and image classifiers
fused = fuse_scores(voice_scores, image_scores, alpha=0.6)


# Loading data from test file to compute accuracy of fused classifier
# Note: This wont work when test data is stored in one folder (expects folder structre from assignment)
test_data = {}
for i in range(1, 32):
    path = os.path.join(path_test_data, str(i))
    # Loads folder name of each voice recording
    for fname in os.listdir(path):
        if fname.endswith('.wav'):  
            name_wo_ext = os.path.splitext(fname)[0]
            test_data[name_wo_ext] = i


#Computing classifier accuracy
correct = 0
total = 0
for file_id, predicted_class, scores in fused:
    # Compare actual class from test data and predicted class from results 
    true_class = test_data[file_id]
    if true_class == predicted_class:
        correct += 1
    total += 1

accuracy = correct / total * 100.0
print("Combined classifier recognition accuracy: {:.2f}% ({} out of {})".format(accuracy, correct, total))

# Write results into .txt file
with open("combined_results.txt", "w", encoding="ascii") as f:
    for file_id, predicted_class, scores in fused:
        line = f"{file_id} {predicted_class} " + " ".join([f"{s:.2f}" for s in scores])
        f.write(line + "\n")

print("Done writing combined classification results to combined_results.txt")
