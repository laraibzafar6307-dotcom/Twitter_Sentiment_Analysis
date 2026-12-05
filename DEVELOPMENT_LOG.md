# Development Log – Twitter Sentiment Analysis

## Project Development History

### Phase 1: Project Setup
- Created the project directory.
- Configured Python virtual environment.
- Installed required Python libraries.
- Added the Twitter US Airline Sentiment dataset.

### Phase 2: Data Exploration
- Inspected the dataset using Pandas.
- Identified the text and sentiment columns.
- Checked missing values and duplicate records.
- Removed 36 duplicate records.
- Final dataset contains 14,604 records.

### Phase 3: Text Preprocessing
Implemented text cleaning techniques:
- Lowercase conversion
- URL removal
- Mention removal
- Hashtag symbol removal
- Unnecessary character removal
- Whitespace normalization

### Phase 4: Model Development
- Implemented TF-IDF for feature extraction.
- Used Logistic Regression for classification.
- Applied an 80/20 train-test split.
- Used stratified sampling.

### Phase 5: Model Experiments

**Experiment 1: Initial Logistic Regression**
- Accuracy: 78.95%

**Experiment 2: Balanced Logistic Regression**
- Applied balanced class weights.
- Accuracy: 76.58%
- Improved recall for neutral and positive classes.

The balanced model was selected to achieve more balanced class-wise performance, despite a decrease in overall accuracy.

### Phase 6: Application Development
- Developed a Streamlit interface.
- Added a tweet input field.
- Integrated the trained model.
- Added positive, negative, and neutral prediction results.

### Phase 7: GitHub Integration
- Initialized a Git repository.
- Added project files.
- Connected the local repository to GitHub.
- Uploaded the project to the remote repository.

### Current Status
The project documentation and application are being refined. Further testing and evaluation are planned.

## Important Note
Model accuracy and predictions are based on the Twitter US Airline Sentiment dataset and may not represent sentiment accurately in every real-world situation.